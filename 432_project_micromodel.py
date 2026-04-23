# This project was completed with the use of Claude Sonnet 4.6

"""
ECEN 432 Final Project - Python Micromodel
============================================
Papers used:
  [1] Sze et al., "Hardware for Machine Learning: Challenges and Opportunities"
      MIT, IEEE CICC 2017
  [2] Chen et al., "AI+HW 2035: Shaping the Next Decade"
      NSF Workshop Vision Paper, arXiv 2026

What this micromodel covers:
  Section 1 - Quantization and ADC precision effects on inference accuracy
  Section 2 - Memory hierarchy energy cost model (from Sze et al. Figure 7)
  Section 3 - Dataflow strategy energy comparison (WS, OS, NLR, RS)
  Section 4 - Mixed-signal MAC simulation with analog noise
  Section 5 - Sparsity-based energy reduction model
  Section 6 - AI+HW 2035 efficiency roadmap projection
  Section 7 - ADC SQNR and ENOB theory (ECEN 432 signal conversion fundamentals)
  Section 8 - SAR ADC capacitor array energy model (explains bit-width choices)
  Section 9 - Compute-in-memory vs digital MAC energy breakdown

All plots are saved to '432_project_results.png' in the same folder as this script.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os

np.random.seed(42)


# ===========================================================================
# SECTION 1: QUANTIZATION AND ADC PRECISION
# ===========================================================================
#
# Sze et al. Section VI-A and Section VII establish that:
#   - Inference can use reduced bit-width while training stays in full float
#   - ADC resolution directly controls how precisely weights and activations
#     are represented in analog/mixed-signal MAC circuits
#   - Paper ref [69,70]: 3-bit weights and 6-bit inputs used for Adaboost MAC
#   - Paper ref [52]: Commercial hardware supports 8-bit integer operations
#   - 1-bit extreme: binary weights [ref 55-57] at the cost of accuracy
#
# AI+HW 2035 Table 1 (Algorithms/Models row):
#   Quantization and pruning listed as key algorithmic efficiency techniques
#
# The simulation below trains a small network on a toy classification task,
# then runs inference at different bit-widths to show accuracy degradation.
# The bit-width directly maps to the ADC resolution in a mixed-signal system.
# ===========================================================================

def quantize_array(x, n_bits):
    """
    Simulate fixed-point quantization at n_bits resolution.
    This models the effect of an ADC or DAC with n_bits of precision.
    Lower n_bits = coarser ADC = more quantization error = less accurate MAC.
    """
    if n_bits >= 32:
        return x.copy()

    x_min = x.min()
    x_max = x.max()
    scale = (x_max - x_min) / (2 ** n_bits - 1 + 1e-12)

    x_int = np.round((x - x_min) / scale)
    x_int = np.clip(x_int, 0, 2 ** n_bits - 1)
    return x_int * scale + x_min


def relu(x):
    return np.maximum(0, x)


def softmax(x):
    # Subtract max for numerical stability
    shifted = x - x.max(axis=1, keepdims=True)
    e = np.exp(shifted)
    return e / (e.sum(axis=1, keepdims=True) + 1e-12)


def generate_spiral_data(n_per_class=300, n_classes=3):
    """
    Generate a spiral 2D dataset with n_classes.
    Simple but non-linearly separable, so a small network is needed.
    """
    X = np.zeros((n_per_class * n_classes, 2))
    y = np.zeros(n_per_class * n_classes, dtype=int)
    for c in range(n_classes):
        ix = range(n_per_class * c, n_per_class * (c + 1))
        r = np.linspace(0.0, 1.0, n_per_class)
        theta = np.linspace(c * 4, (c + 1) * 4, n_per_class) + \
                np.random.randn(n_per_class) * 0.25
        X[ix] = np.c_[r * np.sin(theta), r * np.cos(theta)]
        y[ix] = c
    return X, y


class TwoLayerNet:
    """
    Two-layer fully connected neural network.

    Training happens in full float32 precision (as in real systems, training
    is done in the cloud with high precision). At inference time, weights and
    activations are quantized to simulate what happens when an edge device
    runs inference through a mixed-signal accelerator with limited ADC bits.

    Connection to papers:
      Sze et al. Section VII: ADC-based matrix multiplier integrates the
      multiplication into the ADC conversion itself. The ADC bit-width
      directly limits weight and activation resolution.
      Sze et al. Section VI-A: "During inference it is possible to use
      fixed-point representation and substantially reduce the bitwidth."
    """

    def __init__(self, in_dim, hidden_dim, out_dim):
        self.W1 = np.random.randn(in_dim, hidden_dim) * np.sqrt(2.0 / in_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, out_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(out_dim)

    def forward(self, X, weight_bits=32, act_bits=32):
        """
        Forward pass.
        weight_bits: resolution of the weight DAC/storage (ADC equivalent)
        act_bits:    resolution of the activation ADC after each layer
        """
        W1_q = quantize_array(self.W1, weight_bits)
        W2_q = quantize_array(self.W2, weight_bits)

        h = relu(X @ W1_q + self.b1)

        if act_bits < 32:
            h = quantize_array(h, act_bits)

        return softmax(h @ W2_q + self.b2)

    def predict(self, X, weight_bits=32, act_bits=32):
        return np.argmax(self.forward(X, weight_bits, act_bits), axis=1)

    def train(self, X, y, lr=0.5, epochs=1000):
        """Train with full float precision (cloud-side training)."""
        n = X.shape[0]
        for _ in range(epochs):
            # Forward pass
            h_pre = X @ self.W1 + self.b1
            h = relu(h_pre)
            out = softmax(h @ self.W2 + self.b2)

            # Cross-entropy loss gradient
            dout = out.copy()
            dout[range(n), y] -= 1
            dout /= n

            dW2 = h.T @ dout
            db2 = dout.sum(axis=0)

            dh = dout @ self.W2.T
            dh[h_pre <= 0] = 0  # ReLU backward

            dW1 = X.T @ dh
            db1 = dh.sum(axis=0)

            self.W1 -= lr * dW1
            self.b1 -= lr * db1
            self.W2 -= lr * dW2
            self.b2 -= lr * db2


# ===========================================================================
# SECTION 2: MEMORY HIERARCHY ENERGY MODEL
# ===========================================================================
#
# Sze et al. Figure 7 gives the relative energy cost of accessing data
# at each level of the memory hierarchy (normalized to ALU = 1x):
#
#   ALU (arithmetic operation): 1x  (reference)
#   Register File (RF) at PE:   1x
#   Network-on-Chip (NoC):      2x
#   Global Buffer (on-chip):    6x
#   Off-chip DRAM:            200x
#
# The main takeaway is that data movement dominates energy, not computation.
# This motivates analog compute-in-memory (CIM) which eliminates the most
# expensive DRAM reads by keeping weights physically inside the memory cell.
#
# AI+HW 2035 Section 3.1: "Data movement has become the primary bottleneck.
# The energy cost of moving data across memory hierarchies now far exceeds
# that of arithmetic operations."
# ===========================================================================

# Energy cost multipliers from Sze et al. Figure 7
ENERGY_HIERARCHY = {
    'ALU':    1.0,
    'RF':     1.0,
    'NoC':    2.0,
    'Buffer': 6.0,
    'DRAM':   200.0,
}


# ===========================================================================
# SECTION 3: DATAFLOW ENERGY COMPARISON
# ===========================================================================
#
# Sze et al. Section V-B and Figure 10 compare four dataflow strategies
# for running convolutions on a spatial accelerator array.
#
# Dataflow strategies:
#   WS  (Weight Stationary)  - weights stay in PE register file
#   OS  (Output Stationary)  - partial sums stay in PE register file
#   NLR (No Local Reuse)     - all storage goes to global buffer, no PE RF
#   RS  (Row Stationary)     - exploits all three forms of data reuse
#
# Key result: RS is 1.4x to 2.5x more energy-efficient than the others
# because it reduces data movement at ALL levels of the hierarchy.
#
# Connection to ADCs: fewer accesses to expensive DRAM means the system
# can afford higher ADC precision without blowing the energy budget.
# ===========================================================================

def estimate_dataflow_energy(n_MACs, dataflow='RS'):
    """
    Estimate normalized energy for one inference pass under a given dataflow.

    The access fractions below approximate Figure 10 of Sze et al.
    They represent how much of the total MAC count results in accesses
    at each memory level, scaled by that level's energy cost.

    n_MACs: total multiply-accumulate operations (e.g., 724M for AlexNet)
    dataflow: 'WS', 'OS', 'NLR', or 'RS'

    Returns total normalized energy and a per-level breakdown dict.
    """
    # Access fractions per memory level for each dataflow
    # Derived from approximate reading of Sze et al. Figure 10
    # RS is lowest overall; NLR is highest due to large global buffer traffic
    access_profiles = {
        'WS':  {'ALU': 1.0, 'RF': 0.80, 'NoC': 0.90, 'Buffer': 0.90, 'DRAM': 0.80},
        'OS':  {'ALU': 1.0, 'RF': 0.75, 'NoC': 0.85, 'Buffer': 1.10, 'DRAM': 0.90},
        'NLR': {'ALU': 1.0, 'RF': 0.30, 'NoC': 1.20, 'Buffer': 1.30, 'DRAM': 1.00},
        'RS':  {'ALU': 1.0, 'RF': 0.50, 'NoC': 0.60, 'Buffer': 0.50, 'DRAM': 0.50},
    }

    profile = access_profiles[dataflow]
    breakdown = {}
    total = 0.0

    for level, cost in ENERGY_HIERARCHY.items():
        accesses = n_MACs * profile[level]
        energy = accesses * cost
        breakdown[level] = energy
        total += energy

    return total, breakdown


# ===========================================================================
# SECTION 4: MIXED-SIGNAL MAC WITH ANALOG NOISE
# ===========================================================================
#
# Sze et al. Section VII describes several ways MAC operations are moved
# into the analog/mixed-signal domain:
#
#   [ref 68]: Switched capacitor MAC is more energy-efficient than digital
#             despite the ADC/DAC conversion overhead
#   [ref 69]: Matrix-multiplying ADC (the MSBs of multiplications are done
#             using switched capacitors in an 8-bit SAR ADC format)
#   [ref 70]: 2.5 GHz switched-capacitor matrix multiplier with 3-bit
#             weights and 6-bit inputs. 21x reduction in ADC conversions.
#   [ref 71]: Entire convolution layer (conv + max-pool + quantization)
#             computed in the analog domain at the sensor
#
# The tradeoff: analog circuits are noisy. SNR and bit-width both affect
# the accuracy of the MAC output. This section models that tradeoff.
#
# AI+HW 2035 Table 1 (Analog/Mixed-Signal row):
#   "Hybrid digital-analog circuits for matrix multiplication... bring
#    noise, nonlinearity, precision, calibration issues."
# ===========================================================================

def mixed_signal_mac(weights, inputs, n_bits_w=3, n_bits_x=6, snr_db=30):
    """
    Simulate a mixed-signal MAC: quantize inputs and weights (ADC/DAC),
    compute the dot product, then add analog thermal noise.

    n_bits_w:  weight ADC resolution (3-bit as in paper ref [70])
    n_bits_x:  input ADC resolution  (6-bit as in paper ref [70])
    snr_db:    analog circuit signal-to-noise ratio in dB

    Returns the noisy analog MAC result.
    """
    W_q = quantize_array(weights, n_bits_w)
    X_q = quantize_array(inputs,  n_bits_x)

    result = X_q @ W_q  # ideal MAC after quantization

    # Thermal/shot noise from analog circuits
    sig_power = np.mean(result ** 2)
    if sig_power > 1e-12:
        noise_power = sig_power / (10 ** (snr_db / 10.0))
        result = result + np.random.randn(*result.shape) * np.sqrt(noise_power)

    return result


def sweep_analog_mac_error():
    """
    Sweep SNR and bit-width configurations to show the accuracy-efficiency
    tradeoff in mixed-signal MAC units.

    Lower SNR and fewer bits = higher energy efficiency but larger MAC error.
    The results feed directly into the accuracy vs energy tradeoff discussed
    in Sze et al. Figure 12 and AI+HW 2035 Section 3.
    """
    n_in   = 64
    n_out  = 10
    batch  = 100

    W = np.random.randn(n_in, n_out) * 0.1
    X = np.random.randn(batch, n_in)
    ideal_result = X @ W  # full-precision reference

    snr_range = [5, 10, 15, 20, 25, 30, 40, 50]

    # Bit configurations: (weight_bits, input_bits, label)
    bit_configs = [
        (1, 4,  '1b weights / 4b inputs (binary)'),
        (3, 6,  '3b weights / 6b inputs (paper ref [70])'),
        (4, 8,  '4b weights / 8b inputs'),
        (8, 8,  '8b weights / 8b inputs (near-digital)'),
    ]

    sweep_results = {}
    for bw, bx, label in bit_configs:
        errors = []
        for snr in snr_range:
            analog_out = mixed_signal_mac(W, X, n_bits_w=bw, n_bits_x=bx, snr_db=snr)
            # Normalized RMSE relative to signal standard deviation
            rmse = np.sqrt(np.mean((analog_out - ideal_result) ** 2))
            rmse_norm = rmse / (np.std(ideal_result) + 1e-12)
            errors.append(rmse_norm)
        sweep_results[label] = errors

    return snr_range, sweep_results


# ===========================================================================
# SECTION 5: SPARSITY-BASED ENERGY REDUCTION
# ===========================================================================
#
# Sze et al. Section VI-B (Sparsity):
#   - Eyeriss accelerator skips reads and MACs when input is zero: 45% energy
#     reduction in practice (Sze et al. ref [47])
#   - Basis projection creates 56% sparse weights (Figure 11)
#   - HOG sparse input preprocessing: 24% power reduction (ref [48])
#   - DNN pruning: remove weights below a threshold, then retrain
#
# AI+HW 2035 Table 1 (Algorithms/Models row):
#   "Sparse, low-rank, and structured models" listed as key technique
#   "Quantization, pruning, and advanced model compression" also listed
#
# The energy model below shows how Eyeriss-style zero-skipping hardware
# translates sparsity directly into energy savings.
# ===========================================================================

def model_sparsity_energy(sparsity_fractions):
    """
    Model energy savings from sparsity with hardware zero-skipping.

    When a weight or activation is exactly zero, the MAC unit can be gated
    off (Eyeriss-style). The savings scale roughly linearly with sparsity,
    but some control overhead remains (~15% of base energy for address
    decode logic, sparsity detection, etc.).

    sparsity_fractions: array of values in [0, 1]
    Returns: array of energy saving percentages
    """
    base_energy      = 1.0
    control_overhead = 0.15 * base_energy  # overhead that cannot be eliminated

    savings = []
    for s in sparsity_fractions:
        active_fraction = 1.0 - s
        energy = control_overhead + active_fraction * (base_energy - control_overhead)
        savings.append((base_energy - energy) / base_energy * 100.0)

    return np.array(savings)


# ===========================================================================
# SECTION 6: AI+HW 2035 EFFICIENCY ROADMAP
# ===========================================================================
#
# Chen et al. (AI+HW 2035) Figures 2 and 3 show:
#   - Accuracy improves over time even as model sizes decrease
#   - The target is 1000x efficiency improvement by 2035
#   - Path: ~10x from algorithms + ~20x from silicon + ~5x from system-level
#   - Measured as "intelligence per joule"
#
# This section reconstructs approximate trend lines inspired by that data
# to illustrate the co-design roadmap concept numerically.
# ===========================================================================

def get_roadmap_data():
    """
    Approximate data points inspired by AI+HW 2035 Figures 2 and 3.
    Years 2020 to 2035 show combined algorithm+hardware efficiency gains.

    Real reference models (approximate):
      2020: GPT-3 scale, ~350B params, baseline
      2022: PaLM scale
      2023: LLaMA-65B, LLaMA-2-70B, Mistral-7B family
      2024: LLaMA-3.1, Phi-3, Gemma-2, Qwen-2
      2025 onward: projections toward 2035 target
    """
    years = np.array([2020, 2021, 2022, 2023, 2024, 2025, 2027, 2030, 2035])

    # Normalized efficiency relative to 2020 (=1.0)
    # Combines algorithmic improvements, silicon advances, and system-level gains
    efficiency = np.array([1.0, 1.6, 3.2, 7.0, 15.0, 28.0, 80.0, 280.0, 1000.0])

    # Benchmark accuracy (normalized to 0-1 scale, approximate)
    accuracy = np.array([0.72, 0.76, 0.81, 0.86, 0.90, 0.92, 0.95, 0.97, 0.985])

    # Model size in GB to achieve that accuracy level
    model_size_gb = np.array([350.0, 200.0, 120.0, 65.0, 35.0, 18.0, 8.0, 3.0, 1.0])

    return years, efficiency, accuracy, model_size_gb


# ===========================================================================
# SECTION 7: ADC SQNR AND ENOB THEORY
# ===========================================================================
#
# This section applies the core ADC theory from ECEN 432 directly to the
# mixed-signal ML context from Section 4.
#
# Ideal SQNR formula for a sinusoidal full-scale input (standard derivation):
#
#   Quantization noise power = LSB^2 / 12 = (Vfs / 2^N)^2 / 12
#   Sinusoidal signal power  = (Vfs/2)^2 / 2 = Vfs^2 / 8
#   SQNR = signal / noise = (Vfs^2/8) / (Vfs^2 / (12 * 4^N)) = 1.5 * 4^N
#   SQNR_dB = 10*log10(1.5 * 4^N) = 6.02*N + 1.76  [dB]
#
# In a real ADC, thermal noise from the comparator adds a fixed noise floor
# that limits ENOB at high bit counts (N > 12 for typical CMOS design).
# For the low bit-widths used in ML (N = 1-8), quantization noise dominates
# and ENOB stays close to N.
#
#   ENOB = (SINAD_measured - 1.76) / 6.02
#
# Connection to Section 4: the SNR_dB parameter in the analog MAC model
# maps directly to this ENOB relationship. At SNR = 30 dB:
#   ENOB_effective = (30 - 1.76) / 6.02 = 4.69 bits
# This is why the 3b/6b configuration (paper ref [70]) can tolerate 25-30 dB
# circuit SNR without catastrophic loss in MAC accuracy.
# ===========================================================================

def compute_adc_sqnr(bit_range):
    """
    Compute ideal and realistic SQNR for ADC resolutions 1 through 16 bits.

    Returns:
        ideal_sqnr_dB:     theoretical 6.02*N + 1.76 [dB]
        realistic_sqnr_dB: degraded by ~-78 dBFS thermal noise floor
        enob:              effective number of bits from realistic SQNR
    """
    N = np.array(bit_range, dtype=float)

    # Ideal: pure quantization noise limit
    ideal_sqnr_dB = 6.02 * N + 1.76

    # Realistic: add thermal noise floor from comparator circuit
    # -78 dBFS is typical for a CMOS comparator at moderate speed
    noise_floor_dBFS = -78.0
    sig_power = 1.0

    q_noise      = sig_power * 10.0 ** (-ideal_sqnr_dB / 10.0)
    thermal_noise = sig_power * 10.0 ** (noise_floor_dBFS / 10.0)

    total_noise       = q_noise + thermal_noise
    realistic_sqnr_dB = 10.0 * np.log10(sig_power / total_noise)
    enob              = (realistic_sqnr_dB - 1.76) / 6.02

    return ideal_sqnr_dB, realistic_sqnr_dB, enob


# ===========================================================================
# SECTION 8: SAR ADC CAPACITOR ARRAY ENERGY MODEL
# ===========================================================================
#
# The Successive Approximation Register (SAR) ADC is the dominant topology
# in mixed-signal ML accelerators. Both refs [69] and [70] in Sze et al.
# use switched-capacitor approaches built around the same binary-weighted
# capacitor DAC principle used in a SAR ADC.
#
# Binary-weighted capacitor array structure:
#   C_unit, 2*C_unit, 4*C_unit, ..., 2^(N-1)*C_unit, plus a dummy capacitor
#   Total array capacitance: C_total = 2^N * C_unit
#
# Average energy drawn from Vref per conversion (uniform input distribution):
#   E_avg = C_unit * Vref^2 * (2^N - 1) / 4
#         ~ C_unit * Vref^2 * 2^(N-2) for large N
#
# This exponential growth explains a key design choice in Sze et al. ref [70]:
#   - 3-bit weights vs 8-bit: (2^8-1)/(2^3-1) = 36.4x less capacitor energy
#   - 6-bit inputs vs 8-bit:  (2^8-1)/(2^6-1) = 4.0x less energy
#
# The capacitor array also directly implements the multiplication in a
# switched-capacitor MAC -- the weight IS the capacitor ratio.
#
# Reference: Ginsburg & Chandrakasan, "500-MS/s 5-bit ADC in 65nm CMOS,"
# IEEE JSSC 2006 -- standard derivation of E_avg for charge redistribution SAR.
# ===========================================================================

def compute_sar_energy(bit_range, C_unit_fF=1.0, V_ref=1.0):
    """
    Model capacitor array energy per conversion for a binary-weighted SAR ADC.

    C_unit_fF: unit capacitor size in femtofarads (1 fF is realistic in 28nm CMOS)
    V_ref:     reference voltage (normalized to 1.0 V)

    Returns E_avg in femtojoules (fJ).
    """
    N = np.array(bit_range, dtype=float)
    C_unit = C_unit_fF * 1e-15          # fF -> F
    E_J    = C_unit * V_ref**2 * (2.0**N - 1.0) / 4.0
    return E_J * 1e15                   # J -> fJ


# ===========================================================================
# SECTION 9: COMPUTE-IN-MEMORY vs DIGITAL MAC ENERGY BREAKDOWN
# ===========================================================================
#
# Combining the memory hierarchy (Section 2) and ADC theory (Sections 7, 8):
# a conventional digital MAC must fetch every weight from DRAM (200x cost),
# while a compute-in-memory (CIM) analog MAC stores weights as capacitor
# ratios and never issues a DRAM read.
#
# Digital MAC energy per operation (weight fetched from DRAM, worst case):
#   DRAM weight fetch:       200 reference units  (Sze et al. Figure 7)
#   Buffer (input read):       6 reference units
#   NoC transfer:              2 reference units
#   RF / PE:                   1 reference unit
#   ALU multiply:              1 reference unit
#   TOTAL:                  ~210 reference units
#
# CIM analog MAC energy per operation (switched-capacitor, ref [68-70]):
#   DRAM:                      0  (weights live as capacitor ratios)
#   Buffer:                    0  (inputs sampled directly at the array)
#   NoC:                       0  (fully local computation)
#   Analog multiply:         ~0.1  (charge redistribution, sub-threshold)
#   Output ADC (amortized):  ~2.0  (shared across N MACs before digitization)
#   TOTAL:                   ~2.1 reference units
#
# Net CIM advantage: ~100x, consistent with claims in AI+HW 2035 Section 3.1.
#
# The 21x reduction in ADC conversions from Sze et al. ref [70] comes from
# having N=21 inputs: instead of 21 separate input ADCs, only 1 output ADC
# is needed because the capacitor array accumulates all products at once.
# ===========================================================================

def compute_cim_vs_digital():
    """
    Return the per-component energy breakdown for Digital MAC vs CIM MAC.
    Values are in normalized reference units (ALU = 1.0, per Sze et al.).
    """
    components = [
        'DRAM\n(Weight)',
        'Buffer\n(Input)',
        'NoC',
        'RF / PE',
        'Compute\n(Multiply)',
        'Output ADC\n(Amortized)',
    ]
    digital = np.array([200.0, 6.0, 2.0, 1.0, 1.0, 0.0])
    cim     = np.array([0.0,   0.0, 0.0, 0.0, 0.1, 2.0])

    return components, digital, cim


# ===========================================================================
# MAIN: RUN ALL SIMULATIONS
# ===========================================================================

def run_simulations():
    print("ECEN 432 Final Project Simulations")
    print("=" * 55)

    # ---- Section 1: Train network, sweep quantization ----
    print("\n[1/8] Training network and sweeping ADC bit-width...")
    X, y = generate_spiral_data(n_per_class=300, n_classes=3)

    perm  = np.random.permutation(len(X))
    split = int(0.8 * len(X))
    X_tr, X_te = X[perm[:split]], X[perm[split:]]
    y_tr, y_te = y[perm[:split]], y[perm[split:]]

    net = TwoLayerNet(in_dim=2, hidden_dim=64, out_dim=3)
    net.train(X_tr, y_tr, lr=0.5, epochs=1200)

    bit_widths = [1, 2, 3, 4, 5, 6, 8, 16, 32]
    quant_acc  = []

    for bits in bit_widths:
        preds = net.predict(X_te, weight_bits=bits, act_bits=32)
        acc   = np.mean(preds == y_te) * 100.0
        quant_acc.append(acc)
        print(f"   {bits:2d}-bit weights -> accuracy: {acc:.1f}%")

    fp_acc = quant_acc[-1]
    print(f"   Full precision (32-bit) baseline: {fp_acc:.1f}%")

    # ---- Section 2/3: Dataflow energy ----
    print("\n[2/8] Computing dataflow energy (AlexNet: 724M MACs)...")
    alexnet_MACs = 724e6  # from Sze et al. Table I

    dataflows    = ['WS', 'OS', 'NLR', 'RS']
    df_total     = {}
    df_breakdown = {}

    for df in dataflows:
        total, bkd = estimate_dataflow_energy(alexnet_MACs, dataflow=df)
        df_total[df]     = total
        df_breakdown[df] = bkd
        print(f"   {df:4s}: normalized energy = {total:.3e}")

    ws_energy = df_total['WS']
    df_norm   = {k: v / ws_energy for k, v in df_total.items()}
    print(f"\n   RS is {1.0/df_norm['RS']:.2f}x more efficient than WS")

    # ---- Section 4: Analog MAC sweep ----
    print("\n[3/8] Sweeping mixed-signal MAC error vs SNR and bit-width...")
    snr_range, analog_sweep = sweep_analog_mac_error()

    # ---- Section 5: Sparsity ----
    print("\n[4/8] Computing sparsity energy savings...")
    sparsity_arr = np.linspace(0, 0.90, 100)
    sav_arr      = model_sparsity_energy(sparsity_arr)

    ref_points = {
        'HOG input preprocessing (24%)':   (0.24, model_sparsity_energy([0.24])[0]),
        'Eyeriss activation gating (45%)': (0.45, model_sparsity_energy([0.45])[0]),
        'Basis projection weights (56%)':  (0.56, model_sparsity_energy([0.56])[0]),
    }
    for label, (s, sav) in ref_points.items():
        print(f"   {label}: {sav:.1f}% energy saved")

    # ---- Section 6: Roadmap ----
    print("\n[5/8] Loading AI+HW 2035 roadmap data...")
    roadmap = get_roadmap_data()

    # ---- Section 7: SQNR / ENOB ----
    print("\n[6/8] Computing ADC SQNR and ENOB vs bit-width...")
    sqnr_bits       = np.arange(1, 17)
    ideal_sqnr, realistic_sqnr, enob = compute_adc_sqnr(sqnr_bits)
    for N, iq, rq, eb in zip(sqnr_bits, ideal_sqnr, realistic_sqnr, enob):
        if N in [3, 6, 8, 12]:
            print(f"   N={N:2d}: ideal SQNR={iq:.1f} dB, "
                  f"realistic={rq:.1f} dB, ENOB={eb:.2f} bits")

    # ---- Section 8: SAR energy ----
    print("\n[7/8] Computing SAR ADC capacitor array energy...")
    sar_bits   = np.arange(1, 17)
    sar_energy = compute_sar_energy(sar_bits, C_unit_fF=1.0, V_ref=1.0)

    e3  = compute_sar_energy([3],  C_unit_fF=1.0, V_ref=1.0)[0]
    e6  = compute_sar_energy([6],  C_unit_fF=1.0, V_ref=1.0)[0]
    e8  = compute_sar_energy([8],  C_unit_fF=1.0, V_ref=1.0)[0]
    print(f"   3-bit: {e3:.2f} fJ  |  6-bit: {e6:.2f} fJ  |  "
          f"8-bit: {e8:.2f} fJ")
    print(f"   8b -> 3b weight DAC savings: {e8/e3:.1f}x")

    # ---- Section 9: CIM vs digital ----
    print("\n[8/8] Computing CIM vs digital MAC energy breakdown...")
    cim_comps, digital_vals, cim_vals = compute_cim_vs_digital()
    print(f"   Digital MAC total: {digital_vals.sum():.1f} ref units")
    print(f"   CIM MAC total:     {cim_vals.sum():.1f} ref units")
    print(f"   Advantage:         {digital_vals.sum()/cim_vals.sum():.0f}x")

    return {
        'bit_widths':    bit_widths,
        'quant_acc':     quant_acc,
        'fp_acc':        fp_acc,
        'X_te':          X_te,
        'y_te':          y_te,
        'net':           net,
        'df_norm':       df_norm,
        'df_breakdown':  df_breakdown,
        'df_total':      df_total,
        'alexnet_MACs':  alexnet_MACs,
        'snr_range':     snr_range,
        'analog_sweep':  analog_sweep,
        'sparsity_arr':  sparsity_arr,
        'sav_arr':       sav_arr,
        'ref_points':    ref_points,
        'roadmap':       roadmap,
        # Sections 7-9
        'sqnr_bits':       sqnr_bits,
        'ideal_sqnr':      ideal_sqnr,
        'realistic_sqnr':  realistic_sqnr,
        'enob':            enob,
        'sar_bits':        sar_bits,
        'sar_energy':      sar_energy,
        'sar_e3':          e3,
        'sar_e6':          e6,
        'sar_e8':          e8,
        'cim_comps':       cim_comps,
        'digital_vals':    digital_vals,
        'cim_vals':        cim_vals,
    }


def print_summary_table(sim):
    """
    Print a clean summary table for the report (Part c).
    """
    print("\n" + "=" * 55)
    print("SUMMARY TABLE (for report, Part c)")
    print("=" * 55)

    print("\n--- Quantization Accuracy (Section 1) ---")
    print(f"{'Bit-Width':<12}{'Accuracy (%)':<16}{'Drop from FP':<14}")
    print("-" * 42)
    for bw, acc in zip(sim['bit_widths'], sim['quant_acc']):
        drop = sim['fp_acc'] - acc
        print(f"{bw:<12}{acc:<16.1f}{drop:<14.2f}")

    print("\n--- Dataflow Energy (Section 3, normalized to WS) ---")
    print(f"{'Dataflow':<10}{'Norm. Energy':<16}{'vs WS':<12}")
    print("-" * 38)
    for df, e_norm in sim['df_norm'].items():
        comparison = f"{e_norm:.3f}x"
        print(f"{df:<10}{e_norm:<16.3f}{comparison:<12}")

    print("\n--- Memory Hierarchy Energy Reference (Section 2) ---")
    print(f"{'Level':<12}{'Relative Cost':<16}")
    print("-" * 28)
    for level, cost in ENERGY_HIERARCHY.items():
        print(f"{level:<12}{cost:<16.0f}")

    print("\n--- Sparsity Energy Savings (Section 5) ---")
    print(f"{'Sparsity':<12}{'Energy Saved (%)':<18}{'Source':<30}")
    print("-" * 60)
    for label, (s, sav) in sim['ref_points'].items():
        print(f"{s*100:.0f}%{'':<10}{sav:<18.1f}{label:<30}")

    print("\n--- AI+HW 2035 Roadmap (Section 6) ---")
    years, eff, acc, size = sim['roadmap']
    print(f"{'Year':<8}{'Efficiency (x2020)':<22}{'Accuracy':<12}{'Model Size (GB)':<16}")
    print("-" * 58)
    for yr, ef, ac, sz in zip(years, eff, acc, size):
        print(f"{yr:<8}{ef:<22.0f}{ac*100:<12.1f}{sz:<16.0f}")

    print("\n--- ADC SQNR Reference Points (Section 7) ---")
    print(f"{'N (bits)':<12}{'Ideal SQNR (dB)':<20}{'Realistic (dB)':<18}{'ENOB':<8}")
    print("-" * 58)
    for N, iq, rq, eb in zip(sim['sqnr_bits'], sim['ideal_sqnr'],
                              sim['realistic_sqnr'], sim['enob']):
        if N in [1, 2, 3, 4, 6, 8, 10, 12, 14, 16]:
            print(f"{N:<12}{iq:<20.2f}{rq:<18.2f}{eb:<8.2f}")

    print("\n--- SAR Capacitor Array Energy (Section 8) ---")
    print(f"{'N (bits)':<12}{'E_avg (fJ)':<16}{'vs 8-bit':<12}")
    print("-" * 40)
    for N, E in zip(sim['sar_bits'], sim['sar_energy']):
        if N in [1, 2, 3, 4, 6, 8, 10, 12]:
            ratio = sim['sar_e8'] / E if E > 0 else float('inf')
            print(f"{N:<12}{E:<16.2f}{ratio:<12.1f}x")


# ===========================================================================
# PLOTTING  --  11 individual PNG files, one per figure
# ===========================================================================

_PALETTE = ['#1976D2', '#388E3C', '#F57C00', '#C62828', '#7B1FA2']


def _save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  saved: {os.path.basename(path)}")


# ---------------------------------------------------------------
# Figure 1: Quantization accuracy vs bit-width
# ---------------------------------------------------------------
def plot_fig1(sim, base_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    p = _PALETTE

    ax.plot(sim['bit_widths'], sim['quant_acc'],
            'o-', color=p[0], lw=2.2, markersize=7, label='Quantized (test)')
    ax.axhline(sim['fp_acc'], color='gray', ls='--', lw=1.5, label='Full precision (32b)')
    ax.axvspan(2.85, 4.15, alpha=0.18, color='green',
               label='Paper ref [70] range (3b w, 6b x)')
    ax.axvline(8, color='orange', ls=':', lw=2, alpha=0.8,
               label='Commercial 8b support (Sze et al. ref [52])')

    ax.set_xlabel('Weight Bit-Width (= ADC Resolution)', fontsize=11)
    ax.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax.set_title('Figure 1: Quantization Effect on Accuracy\n'
                 'Lower bits = coarser ADC = accuracy loss\n'
                 '(Sze et al. Section VI-A / Section VII)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9, loc='lower right')
    ax.set_xticks(sim['bit_widths'])
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 105])
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig1_quantization_accuracy.png'))


# ---------------------------------------------------------------
# Figure 2: Memory hierarchy energy costs
# ---------------------------------------------------------------
def plot_fig2(sim, base_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    levels     = list(ENERGY_HIERARCHY.keys())
    costs      = list(ENERGY_HIERARCHY.values())
    bar_colors = ['#4CAF50', '#8BC34A', '#FFC107', '#FF9800', '#F44336']

    bars = ax.bar(levels, costs, color=bar_colors, edgecolor='black', lw=0.7)
    ax.set_yscale('log')
    ax.set_ylabel('Relative Energy Cost (log scale)', fontsize=11)
    ax.set_xlabel('Memory Level', fontsize=11)
    ax.set_title('Figure 2: Memory Hierarchy Energy Cost\n'
                 'Data movement dominates, not arithmetic\n'
                 '(Sze et al. Figure 7)',
                 fontsize=11, fontweight='bold')

    for bar, cost in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() * 1.6,
                f'{cost:.0f}x', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.annotate('Analog CIM targets\nthis DRAM access cost',
                xy=(4.0, 200), xytext=(2.5, 70),
                fontsize=9, color='darkblue', style='italic',
                arrowprops=dict(arrowstyle='->', color='darkblue', lw=1.2))
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig2_memory_hierarchy.png'))


# ---------------------------------------------------------------
# Figure 3: Dataflow strategy energy comparison
# ---------------------------------------------------------------
def plot_fig3(sim, base_dir):
    fig, ax = plt.subplots(figsize=(7, 5))
    p        = _PALETTE
    df_names = list(sim['df_norm'].keys())
    df_vals  = list(sim['df_norm'].values())

    bars = ax.bar(df_names, df_vals,
                  color=[p[0], p[1], p[2], p[3]], edgecolor='black', lw=0.7)
    ax.set_ylabel('Normalized Energy (WS = 1.00)', fontsize=11)
    ax.set_xlabel('Dataflow Strategy', fontsize=11)
    ax.set_title('Figure 3: Dataflow Strategy Energy Comparison\n'
                 'AlexNet scale (724M MACs)\n'
                 '(Sze et al. Figure 10)',
                 fontsize=11, fontweight='bold')

    for bar, val in zip(bars, df_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.01,
                f'{val:.2f}x', ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylim([0, max(df_vals) * 1.25])
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig3_dataflow_energy.png'))


# ---------------------------------------------------------------
# Figure 4: Energy breakdown by memory level and dataflow
# ---------------------------------------------------------------
def plot_fig4(sim, base_dir):
    fig, ax      = plt.subplots(figsize=(10, 5))
    df_names     = list(sim['df_norm'].keys())
    level_labels = list(ENERGY_HIERARCHY.keys())
    x            = np.arange(len(df_names))
    w            = 0.14
    level_colors = ['#4CAF50', '#8BC34A', '#FFC107', '#FF9800', '#F44336']
    max_total    = max(sum(sim['df_breakdown'][df].values()) for df in df_names)

    for i, level in enumerate(level_labels):
        vals = [sim['df_breakdown'][df][level] / max_total for df in df_names]
        ax.bar(x + i * w, vals, w,
               label=level, color=level_colors[i], edgecolor='black', lw=0.3)

    ax.set_xticks(x + 2 * w)
    ax.set_xticklabels(df_names, fontsize=12)
    ax.set_ylabel('Normalized Energy Contribution', fontsize=11)
    ax.set_title('Figure 4: Energy Breakdown by Memory Level and Dataflow\n'
                 'RS reduces DRAM and Buffer accesses most -- key to enabling mixed-signal efficiency\n'
                 '(Sze et al. Figure 10)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=10, loc='upper right', title='Memory Level', title_fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig4_energy_breakdown_by_level.png'))


# ---------------------------------------------------------------
# Figure 5: Mixed-signal MAC error vs SNR and bit-width
# ---------------------------------------------------------------
def plot_fig5(sim, base_dir):
    fig, ax     = plt.subplots(figsize=(7, 5))
    p           = _PALETTE
    line_styles = ['-', '--', '-.', ':']

    for i, (label, errors) in enumerate(sim['analog_sweep'].items()):
        lw = 2.5 if '3b' in label else 1.8
        ax.plot(sim['snr_range'], errors,
                line_styles[i % 4], color=p[i % len(p)],
                lw=lw, markersize=6, marker='o', label=label)

    ax.axvline(30, color='gray', ls=':', alpha=0.7, label='Typical circuit SNR = 30 dB')
    ax.set_xlabel('Analog Circuit SNR (dB)', fontsize=11)
    ax.set_ylabel('Normalized MAC RMSE', fontsize=11)
    ax.set_title('Figure 5: Mixed-Signal MAC Error vs SNR\n'
                 'Tradeoff: analog efficiency vs computation accuracy\n'
                 '(Sze et al. Section VII, refs [68-70])',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=8, loc='upper right')
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig5_analog_mac_error.png'))


# ---------------------------------------------------------------
# Figure 6: Sparsity-based energy reduction
# ---------------------------------------------------------------
def plot_fig6(sim, base_dir):
    fig, ax      = plt.subplots(figsize=(7, 5))
    p            = _PALETTE
    s_pct        = sim['sparsity_arr'] * 100
    point_styles = ['r*', 'b^', 'gD']

    ax.plot(s_pct, sim['sav_arr'], '-', color=p[0], lw=2.5)
    ax.fill_between(s_pct, sim['sav_arr'], alpha=0.15, color=p[0])

    for idx, (label, (s, sav)) in enumerate(sim['ref_points'].items()):
        ms = 14 if idx == 0 else 11
        ax.plot(s * 100, sav, point_styles[idx], markersize=ms,
                label=f'{label}  ->  {sav:.1f}% saved')

    ax.set_xlabel('Sparsity Level (%)', fontsize=11)
    ax.set_ylabel('Energy Saving (%)', fontsize=11)
    ax.set_title('Figure 6: Sparsity Energy Reduction\n'
                 'Eyeriss-style zero-gating (Sze et al. Section VI-B)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 90])
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig6_sparsity_energy.png'))


# ---------------------------------------------------------------
# Figure 7: AI+HW 2035 efficiency roadmap
# ---------------------------------------------------------------
def plot_fig7(sim, base_dir):
    years, efficiency, accuracy, _ = sim['roadmap']
    p   = _PALETTE
    fig, ax  = plt.subplots(figsize=(7, 5))
    axb = ax.twinx()

    l1, = ax.semilogy(years, efficiency,
                      'o-', color=p[0], lw=2.5, markersize=7,
                      label='Efficiency gain (x2020)')
    l2, = axb.plot(years, accuracy * 100,
                   's--', color=p[1], lw=2.0, markersize=6,
                   label='Accuracy (%)')

    ax.axhline(1000, color='red', ls=':', lw=1.5, alpha=0.7)
    ax.text(2021, 1300, '1000x target (2035)', fontsize=8, color='red', style='italic')
    ax.axvspan(2025, 2035, alpha=0.05, color='purple')
    ax.text(2028, 2, 'Projected', fontsize=8, color='purple', ha='center', style='italic')

    ax.set_xlabel('Year', fontsize=11)
    ax.set_ylabel('Efficiency (x over 2020)', fontsize=11, color=p[0])
    axb.set_ylabel('Accuracy (%)', fontsize=11, color=p[1])
    ax.set_title('Figure 7: AI+HW 2035 Efficiency Roadmap\n'
                 '10x algo + 20x silicon + 5x system = 1000x\n'
                 '(Chen et al. Figure 2 inspired)',
                 fontsize=11, fontweight='bold')
    ax.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=9, loc='upper left')
    ax.tick_params(axis='y', labelcolor=p[0])
    axb.tick_params(axis='y', labelcolor=p[1])
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig7_efficiency_roadmap.png'))


# ---------------------------------------------------------------
# Figure 8: Model size vs accuracy over time
# ---------------------------------------------------------------
def plot_fig8(sim, base_dir):
    years, _, accuracy, model_size = sim['roadmap']
    fig, ax = plt.subplots(figsize=(7, 5))

    sc = ax.scatter(model_size, accuracy * 100,
                    c=years, cmap='viridis', s=100, zorder=5,
                    edgecolors='black', lw=0.7)
    ax.plot(model_size, accuracy * 100, '-', color='gray', alpha=0.4, lw=1)
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label('Year', fontsize=10)

    ax.set_xlabel('Model Size (GB)', fontsize=11)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('Figure 8: Model Size vs Accuracy Over Time\n'
                 'Smaller models achieving higher accuracy\n'
                 '(Chen et al. Figure 3 inspired)',
                 fontsize=11, fontweight='bold')
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.annotate('2035 goal:\n~1 GB, >98% acc',
                xy=(1, 98.5), xytext=(80, 85),
                fontsize=9, color='purple', style='italic',
                arrowprops=dict(arrowstyle='->', color='purple', lw=1.0),
                bbox=dict(boxstyle='round,pad=0.2', facecolor='lightyellow', alpha=0.8))
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig8_model_size_accuracy.png'))


# ---------------------------------------------------------------
# Figure 9: ADC SQNR and ENOB vs bit-width
# ---------------------------------------------------------------
def plot_fig9(sim, base_dir):
    p   = _PALETTE
    fig, ax  = plt.subplots(figsize=(8, 5))
    axb = ax.twinx()

    ax.plot(sim['sqnr_bits'], sim['ideal_sqnr'],
            '-', color=p[0], lw=2.2, label='Ideal SQNR  (6.02N + 1.76 dB)')
    ax.plot(sim['sqnr_bits'], sim['realistic_sqnr'],
            '--', color=p[2], lw=2.2, label='Realistic SQNR  (-78 dBFS noise floor)')
    axb.plot(sim['sqnr_bits'], sim['enob'],
             ':', color=p[3], lw=2.0, label='ENOB (right axis)')

    for N_mark, color_m, txt in [(3, 'green', '3b weights\nref [70]'),
                                  (6, 'blue',  '6b inputs\nref [70]'),
                                  (8, 'orange', '8b ref [52]')]:
        ax.axvline(N_mark, color=color_m, ls=':', alpha=0.6, lw=1.3)
        ax.text(N_mark + 0.15, 6, txt, fontsize=8, color=color_m,
                va='bottom', style='italic')

    enob_at_30 = (30 - 1.76) / 6.02
    axb.axhline(enob_at_30, color='gray', ls='-.', lw=1.2, alpha=0.8)
    axb.text(12.5, enob_at_30 + 0.3,
             f'ENOB @ 30 dB SNR = {enob_at_30:.1f} bits',
             fontsize=8, color='gray', style='italic')

    ax.set_xlabel('ADC Bit-Width N', fontsize=11)
    ax.set_ylabel('SQNR (dB)', fontsize=11, color=p[0])
    axb.set_ylabel('ENOB (bits)', fontsize=11, color=p[3])
    ax.set_title('Figure 9: ADC SQNR and ENOB vs Bit-Width\n'
                 'Thermal noise limits high-N; quantization noise limits low-N\n'
                 '(ECEN 432 ADC theory -- connects to Figures 1 and 5)',
                 fontsize=11, fontweight='bold')

    lines  = ax.get_lines() + axb.get_lines()
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, fontsize=8.5, loc='upper left')
    ax.tick_params(axis='y', labelcolor=p[0])
    axb.tick_params(axis='y', labelcolor=p[3])
    ax.grid(True, alpha=0.3)
    ax.set_xlim([1, 16])
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig9_adc_sqnr_enob.png'))


# ---------------------------------------------------------------
# Figure 10: SAR ADC capacitor array energy vs bit-width
# ---------------------------------------------------------------
def plot_fig10(sim, base_dir):
    p   = _PALETTE
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.semilogy(sim['sar_bits'], sim['sar_energy'],
                'o-', color=p[0], lw=2.2, markersize=6,
                label='E_avg per conversion  (C_unit = 1 fF, Vref = 1 V)')

    for N_m, E_m, color_m, txt in [
        (3, sim['sar_e3'], 'green',  f"3b: {sim['sar_e3']:.2f} fJ\n(weight DAC, ref [70])"),
        (6, sim['sar_e6'], 'blue',   f"6b: {sim['sar_e6']:.2f} fJ\n(input ADC, ref [70])"),
        (8, sim['sar_e8'], 'orange', f"8b: {sim['sar_e8']:.2f} fJ\n(ref [52])"),
    ]:
        ax.plot(N_m, E_m, 'o', color=color_m, markersize=12, zorder=5)
        ax.annotate(txt, xy=(N_m, E_m),
                    xytext=(N_m + 1.3, E_m * 1.6),
                    fontsize=9, color=color_m, style='italic',
                    arrowprops=dict(arrowstyle='->', color=color_m, lw=1.0))

    ratio = sim['sar_e8'] / sim['sar_e3']
    ax.annotate(f'{ratio:.0f}x less DAC energy\n3b vs 8b weights',
                xy=(5.5, np.sqrt(sim['sar_e3'] * sim['sar_e8'])),
                xytext=(10.5, sim['sar_e3'] * 0.6),
                fontsize=9, color='darkred', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='darkred', lw=1.2))

    ax.set_xlabel('ADC / DAC Bit-Width N', fontsize=11)
    ax.set_ylabel('Energy per Conversion (fJ, log scale)', fontsize=11)
    ax.set_title('Figure 10: SAR ADC Capacitor Array Energy\n'
                 r'$E_{avg} = C_{unit} \cdot V_{ref}^2 \cdot (2^N - 1) / 4$'
                 '\n(explains 3-bit weight choice in Sze et al. ref [70])',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, which='both')
    ax.set_xlim([1, 16])
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig10_sar_capacitor_energy.png'))


# ---------------------------------------------------------------
# Figure 11: CIM vs digital MAC energy breakdown
# ---------------------------------------------------------------
def plot_fig11(sim, base_dir):
    fig, ax = plt.subplots(figsize=(7, 5))

    approaches = ['Digital MAC\n(von Neumann)', 'Analog CIM\n(Switched-Cap)']
    totals     = [sim['digital_vals'].sum(), sim['cim_vals'].sum()]
    colors_11  = ['#E53935', '#1E88E5']

    ax.bar(approaches, totals, color=colors_11, edgecolor='black', lw=1.0,
           width=0.45, zorder=3)
    ax.set_yscale('log')
    ax.set_ylabel('Total Energy (normalized reference units, log scale)', fontsize=11)
    ax.set_title('Figure 11: CIM vs Digital MAC Energy per Operation\n'
                 'Eliminating DRAM weight fetches yields ~100x savings\n'
                 '(Figure 2 hierarchy + Figure 10 SAR ADC -- AI+HW 2035 Sec. 3.1)',
                 fontsize=11, fontweight='bold')

    breakdown_d = "DRAM: 200\nBuffer:  6\nNoC:     2\nRF:      1\nMAC:     1\nADC:     0"
    breakdown_c = "DRAM:  0\nBuffer:  0\nNoC:     0\nRF:      0\nMAC:  0.1\nADC:   2.0"

    ax.text(0, totals[0] * 2.8, breakdown_d, ha='center', fontsize=9,
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#FFECB3', alpha=0.9))
    ax.text(1, totals[1] * 3.5, breakdown_c, ha='center', fontsize=9,
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.4', facecolor='#BBDEFB', alpha=0.9))

    for x_pos, total, color in zip([0, 1], totals, colors_11):
        ax.text(x_pos, total * 0.45, f'{total:.1f}',
                ha='center', va='center', fontsize=13,
                fontweight='bold', color='white')

    ax.annotate('', xy=(1, totals[1]), xytext=(0, totals[0]),
                arrowprops=dict(arrowstyle='<->', color='darkgreen', lw=2.2))
    ax.text(0.5, np.sqrt(totals[0] * totals[1]),
            f'~{totals[0]/totals[1]:.0f}x\nadvantage',
            ha='center', va='center', fontsize=11,
            color='darkgreen', fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', alpha=0.9))

    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim([0.5, totals[0] * 800])
    fig.tight_layout()
    _save(fig, os.path.join(base_dir, 'fig11_cim_vs_digital.png'))


# ---------------------------------------------------------------
# Main: save all 11 figures
# ---------------------------------------------------------------
def plot_all(sim):
    """Save all 11 simulation figures as individual PNG files."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    print("\nSaving figures...")

    plot_fig1(sim,  base_dir)
    plot_fig2(sim,  base_dir)
    plot_fig3(sim,  base_dir)
    plot_fig4(sim,  base_dir)
    plot_fig5(sim,  base_dir)
    plot_fig6(sim,  base_dir)
    plot_fig7(sim,  base_dir)
    plot_fig8(sim,  base_dir)
    plot_fig9(sim,  base_dir)
    plot_fig10(sim, base_dir)
    plot_fig11(sim, base_dir)

    print(f"\nAll 11 figures saved to: {base_dir}")


# ===========================================================================
# ENTRY POINT
# ===========================================================================

if __name__ == '__main__':
    sim_data = run_simulations()
    print_summary_table(sim_data)
    plot_all(sim_data)
    print("\nAll simulations complete.")
