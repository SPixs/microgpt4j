/*
 * The most atomic way to train and run inference for a GPT in pure, dependency-free Java.
 * This file is the complete algorithm. Everything else is just efficiency.
 *
 * Java 21 port of @karpathy's microgpt.py
 * Run: java Microgpt.java
 */

import java.io.InputStream;
import java.net.URI;
import java.net.URL;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.TreeSet;

public final class Microgpt {

    static final long SEED = 42;
    static final Random rng = new Random(SEED); // Let there be order among chaos

    // ---- Hyperparameters ----
    static final int N_LAYER = 1;     // depth of the transformer (number of layers)
    static final int N_EMBD = 16;     // width of the network (embedding dimension)
    static final int BLOCK_SIZE = 16; // maximum context length (longest name is 15 chars)
    static final int N_HEAD = 4;      // number of attention heads
    static final int HEAD_DIM = N_EMBD / N_HEAD;
    static final int NUM_STEPS = 1000;
    static final double LR = 0.01, BETA1 = 0.85, BETA2 = 0.99, EPS_ADAM = 1e-8;

    // ---- Autograd: scalar Value with reverse-mode AD ----
    static final class Value {
        double data, grad;
        final Value[] children;
        final double[] localGrads;
        static final Value[] NO_KIDS = new Value[0];
        static final double[] NO_GRADS = new double[0];

        Value(double data) { this(data, NO_KIDS, NO_GRADS); }
        Value(double data, Value[] children, double[] localGrads) {
            this.data = data; this.children = children; this.localGrads = localGrads;
        }

        Value add(Value o) { return new Value(data + o.data, new Value[]{this, o}, new double[]{1, 1}); }
        Value add(double v) { return add(new Value(v)); }
        Value mul(Value o) { return new Value(data * o.data, new Value[]{this, o}, new double[]{o.data, data}); }
        Value mul(double v) { return mul(new Value(v)); }
        Value pow(double e) { return new Value(Math.pow(data, e), new Value[]{this}, new double[]{e * Math.pow(data, e - 1)}); }
        Value log() { return new Value(Math.log(data), new Value[]{this}, new double[]{1.0 / data}); }
        Value exp() { double ex = Math.exp(data); return new Value(ex, new Value[]{this}, new double[]{ex}); }
        Value relu() { return new Value(Math.max(0, data), new Value[]{this}, new double[]{data > 0 ? 1.0 : 0.0}); }
        Value neg() { return mul(-1.0); }
        Value sub(Value o) { return add(o.neg()); }
        Value div(Value o) { return mul(o.pow(-1)); }

        // Iterative post-order DFS to avoid blowing the JVM stack on deep graphs.
        void backward() {
            ArrayList<Value> topo = new ArrayList<>();
            HashSet<Value> visited = new HashSet<>(); // identity-based: Value uses Object.equals/hashCode
            ArrayDeque<Value> ns = new ArrayDeque<>();
            ArrayDeque<int[]> is = new ArrayDeque<>();
            ns.push(this); is.push(new int[]{-1});
            while (!ns.isEmpty()) {
                Value v = ns.peek();
                int[] ip = is.peek();
                if (ip[0] == -1) {
                    if (!visited.add(v)) { ns.pop(); is.pop(); continue; }
                    ip[0] = 0;
                }
                if (ip[0] < v.children.length) {
                    ns.push(v.children[ip[0]++]);
                    is.push(new int[]{-1});
                } else {
                    topo.add(v);
                    ns.pop(); is.pop();
                }
            }
            this.grad = 1.0;
            for (int i = topo.size() - 1; i >= 0; i--) {
                Value v = topo.get(i);
                for (int k = 0; k < v.children.length; k++) {
                    v.children[k].grad += v.localGrads[k] * v.grad;
                }
            }
        }
    }

    // ---- Tensor ops over Value[] ----
    static Value[] linear(Value[] x, Value[][] w) {
        Value[] out = new Value[w.length];
        for (int i = 0; i < w.length; i++) {
            Value[] row = w[i];
            Value sum = row[0].mul(x[0]);
            for (int j = 1; j < row.length; j++) sum = sum.add(row[j].mul(x[j]));
            out[i] = sum;
        }
        return out;
    }

    static Value[] softmax(Value[] logits) {
        double max = Double.NEGATIVE_INFINITY;
        for (Value v : logits) if (v.data > max) max = v.data;
        Value[] exps = new Value[logits.length];
        for (int i = 0; i < logits.length; i++) exps[i] = logits[i].add(-max).exp();
        Value total = exps[0];
        for (int i = 1; i < exps.length; i++) total = total.add(exps[i]);
        Value[] out = new Value[exps.length];
        for (int i = 0; i < exps.length; i++) out[i] = exps[i].div(total);
        return out;
    }

    static Value[] rmsnorm(Value[] x) {
        Value sq = x[0].mul(x[0]);
        for (int i = 1; i < x.length; i++) sq = sq.add(x[i].mul(x[i]));
        Value scale = sq.mul(1.0 / x.length).add(1e-5).pow(-0.5);
        Value[] out = new Value[x.length];
        for (int i = 0; i < x.length; i++) out[i] = x[i].mul(scale);
        return out;
    }

    // ---- Parameters / state_dict ----
    static final Map<String, Value[][]> state = new LinkedHashMap<>();
    static final List<Value> params = new ArrayList<>();

    static Value[][] matrix(int nout, int nin, double std) {
        Value[][] m = new Value[nout][nin];
        for (int i = 0; i < nout; i++)
            for (int j = 0; j < nin; j++)
                m[i][j] = new Value(rng.nextGaussian() * std);
        return m;
    }

    // ---- Model: GPT-2-style block (rmsnorm, no biases, ReLU MLP) ----
    static Value[] gpt(int tokenId, int posId, List<List<Value[]>> keys, List<List<Value[]>> values) {
        Value[] tokEmb = state.get("wte")[tokenId];
        Value[] posEmb = state.get("wpe")[posId];
        Value[] x = new Value[N_EMBD];
        for (int i = 0; i < N_EMBD; i++) x[i] = tokEmb[i].add(posEmb[i]);
        x = rmsnorm(x); // not redundant: residual connection still flows the un-normed x in backward

        for (int li = 0; li < N_LAYER; li++) {
            // 1) Multi-head self-attention with KV cache
            Value[] xRes = x;
            x = rmsnorm(x);
            Value[] q = linear(x, state.get("layer" + li + ".attn_wq"));
            Value[] k = linear(x, state.get("layer" + li + ".attn_wk"));
            Value[] v = linear(x, state.get("layer" + li + ".attn_wv"));
            keys.get(li).add(k);
            values.get(li).add(v);
            int T = keys.get(li).size();
            double scale = 1.0 / Math.sqrt(HEAD_DIM);
            Value[] xAttn = new Value[N_EMBD];
            int idx = 0;
            for (int h = 0; h < N_HEAD; h++) {
                int hs = h * HEAD_DIM;
                Value[] attnLogits = new Value[T];
                for (int t = 0; t < T; t++) {
                    Value[] kt = keys.get(li).get(t);
                    Value s = q[hs].mul(kt[hs]);
                    for (int j = 1; j < HEAD_DIM; j++) s = s.add(q[hs + j].mul(kt[hs + j]));
                    attnLogits[t] = s.mul(scale);
                }
                Value[] aw = softmax(attnLogits);
                for (int j = 0; j < HEAD_DIM; j++) {
                    Value s = aw[0].mul(values.get(li).get(0)[hs + j]);
                    for (int t = 1; t < T; t++) s = s.add(aw[t].mul(values.get(li).get(t)[hs + j]));
                    xAttn[idx++] = s;
                }
            }
            x = linear(xAttn, state.get("layer" + li + ".attn_wo"));
            for (int i = 0; i < N_EMBD; i++) x[i] = x[i].add(xRes[i]);

            // 2) MLP block
            xRes = x;
            x = rmsnorm(x);
            x = linear(x, state.get("layer" + li + ".mlp_fc1"));
            for (int i = 0; i < x.length; i++) x[i] = x[i].relu();
            x = linear(x, state.get("layer" + li + ".mlp_fc2"));
            for (int i = 0; i < N_EMBD; i++) x[i] = x[i].add(xRes[i]);
        }
        return linear(x, state.get("lm_head"));
    }

    public static void main(String[] args) throws Exception {
        // ---- Dataset: list of names, one per line ----
        Path inputPath = Path.of("input.txt");
        if (!Files.exists(inputPath)) {
            URL url = URI.create("https://raw.githubusercontent.com/karpathy/makemore/988aa59/names.txt").toURL();
            try (InputStream in = url.openStream()) { Files.copy(in, inputPath); }
        }
        List<String> docs = new ArrayList<>();
        for (String line : Files.readAllLines(inputPath)) {
            String s = line.strip();
            if (!s.isEmpty()) docs.add(s);
        }
        Collections.shuffle(docs, rng);
        System.out.println("num docs: " + docs.size());

        // ---- Tokenizer: char -> int id; +1 for BOS ----
        TreeSet<Character> charSet = new TreeSet<>();
        for (String d : docs) for (int i = 0; i < d.length(); i++) charSet.add(d.charAt(i));
        char[] uchars = new char[charSet.size()];
        int u = 0;
        for (char c : charSet) uchars[u++] = c;
        int[] charToId = new int[128];
        Arrays.fill(charToId, -1);
        for (int i = 0; i < uchars.length; i++) charToId[uchars[i]] = i;
        final int BOS = uchars.length;
        final int vocabSize = uchars.length + 1;
        System.out.println("vocab size: " + vocabSize);

        // ---- Parameters ----
        state.put("wte", matrix(vocabSize, N_EMBD, 0.08));
        state.put("wpe", matrix(BLOCK_SIZE, N_EMBD, 0.08));
        state.put("lm_head", matrix(vocabSize, N_EMBD, 0.08));
        for (int i = 0; i < N_LAYER; i++) {
            state.put("layer" + i + ".attn_wq", matrix(N_EMBD, N_EMBD, 0.08));
            state.put("layer" + i + ".attn_wk", matrix(N_EMBD, N_EMBD, 0.08));
            state.put("layer" + i + ".attn_wv", matrix(N_EMBD, N_EMBD, 0.08));
            state.put("layer" + i + ".attn_wo", matrix(N_EMBD, N_EMBD, 0.08));
            state.put("layer" + i + ".mlp_fc1", matrix(4 * N_EMBD, N_EMBD, 0.08));
            state.put("layer" + i + ".mlp_fc2", matrix(N_EMBD, 4 * N_EMBD, 0.08));
        }
        for (Value[][] mat : state.values())
            for (Value[] row : mat)
                Collections.addAll(params, row);
        System.out.println("num params: " + params.size());

        // ---- Try loading pre-trained weights; otherwise train ----
        Path weightsPath = Path.of("model.txt");
        boolean loaded = false;
        if (Files.exists(weightsPath)) {
            List<String> lines = Files.readAllLines(weightsPath);
            if (lines.size() == params.size()) {
                for (int i = 0; i < params.size(); i++)
                    params.get(i).data = Double.parseDouble(lines.get(i).strip());
                loaded = true;
                System.out.println("loaded weights from " + weightsPath);
            }
        }

        if (!loaded) {
        // ---- Adam buffers ----
        double[] mBuf = new double[params.size()];
        double[] vBuf = new double[params.size()];

        // ---- Training loop ----
        for (int step = 0; step < NUM_STEPS; step++) {
            String doc = docs.get(step % docs.size());
            int[] tokens = new int[doc.length() + 2];
            tokens[0] = BOS;
            tokens[tokens.length - 1] = BOS;
            for (int i = 0; i < doc.length(); i++) tokens[i + 1] = charToId[doc.charAt(i)];
            int n = Math.min(BLOCK_SIZE, tokens.length - 1);

            List<List<Value[]>> keys = new ArrayList<>();
            List<List<Value[]>> values = new ArrayList<>();
            for (int li = 0; li < N_LAYER; li++) { keys.add(new ArrayList<>()); values.add(new ArrayList<>()); }

            Value totalLoss = null;
            for (int posId = 0; posId < n; posId++) {
                int tokenId = tokens[posId], targetId = tokens[posId + 1];
                Value[] logits = gpt(tokenId, posId, keys, values);
                Value[] probs = softmax(logits);
                Value lossT = probs[targetId].log().neg();
                totalLoss = (totalLoss == null) ? lossT : totalLoss.add(lossT);
            }
            Value loss = totalLoss.mul(1.0 / n);
            loss.backward();

            double lrT = LR * (1.0 - (double) step / NUM_STEPS); // linear LR decay
            for (int i = 0; i < params.size(); i++) {
                Value p = params.get(i);
                mBuf[i] = BETA1 * mBuf[i] + (1 - BETA1) * p.grad;
                vBuf[i] = BETA2 * vBuf[i] + (1 - BETA2) * p.grad * p.grad;
                double mHat = mBuf[i] / (1 - Math.pow(BETA1, step + 1));
                double vHat = vBuf[i] / (1 - Math.pow(BETA2, step + 1));
                p.data -= lrT * mHat / (Math.sqrt(vHat) + EPS_ADAM);
                p.grad = 0;
            }
            System.out.printf("step %4d / %4d | loss %.4f\r", step + 1, NUM_STEPS, loss.data);
        }
        // ---- Save trained weights ----
        try (var bw = Files.newBufferedWriter(weightsPath)) {
            for (Value p : params) { bw.write(Double.toString(p.data)); bw.newLine(); }
        }
        System.out.println("\nsaved weights to " + weightsPath);
        } // end if (!loaded)

        // ---- Inference: sample new names ----
        double temperature = 0.5;
        System.out.println("\n--- inference (new, hallucinated names) ---");
        for (int s = 0; s < 20; s++) {
            List<List<Value[]>> keys = new ArrayList<>();
            List<List<Value[]>> values = new ArrayList<>();
            for (int li = 0; li < N_LAYER; li++) { keys.add(new ArrayList<>()); values.add(new ArrayList<>()); }
            int tokenId = BOS;
            StringBuilder sb = new StringBuilder();
            for (int posId = 0; posId < BLOCK_SIZE; posId++) {
                Value[] logits = gpt(tokenId, posId, keys, values);
                Value[] scaled = new Value[logits.length];
                for (int i = 0; i < logits.length; i++) scaled[i] = logits[i].mul(1.0 / temperature);
                Value[] probs = softmax(scaled);
                double total = 0;
                double[] w = new double[probs.length];
                for (int i = 0; i < probs.length; i++) { w[i] = probs[i].data; total += w[i]; }
                double r = rng.nextDouble() * total;
                double acc = 0;
                int chosen = probs.length - 1;
                for (int i = 0; i < probs.length; i++) { acc += w[i]; if (r < acc) { chosen = i; break; } }
                if (chosen == BOS) break;
                sb.append(uchars[chosen]);
                tokenId = chosen;
            }
            System.out.printf("sample %2d: %s%n", s + 1, sb.toString());
        }
    }
}
