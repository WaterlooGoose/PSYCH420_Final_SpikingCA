"""
PSYCH420: A spiking cognitive architecture built with nengo

This simulates a stimulus matching task.
"""

import numpy as np
import nengo

from nengo.connection import Connection
from nengo.exceptions import ObsoleteError
from nengo.network import Network
from nengo.networks.ensemblearray import EnsembleArray
from nengo.node import Node

# Input gated memory
# Source: Nengo's official GitHub: nengo/nengo/networks/workingmemory.py (unchanged)
class InputGatedMemory(Network):
    def __init__(
        self,
        n_neurons,
        dimensions,
        feedback=1.0,
        difference_gain=1.0,
        recurrent_synapse=0.1,
        difference_synapse=None,
        **kwargs,
    ):
        if "net" in kwargs:
            raise ObsoleteError("The 'net' argument is no longer supported.")
        kwargs.setdefault("label", "Input gated memory")
        super().__init__(**kwargs)

        if difference_synapse is None:
            difference_synapse = recurrent_synapse

        n_total_neurons = n_neurons * dimensions

        with self:
            # Integrator that stores the value
            self.mem = EnsembleArray(n_neurons, dimensions, label="mem")
            Connection(self.mem.output, self.mem.input,
                       transform=feedback, synapse=recurrent_synapse)

            # Difference between input and stored value drives updating
            self.diff = EnsembleArray(n_neurons, dimensions, label="diff")
            Connection(self.mem.output, self.diff.input, transform=-1)
            Connection(self.diff.output, self.mem.input,
                       transform=difference_gain, synapse=difference_synapse)

            # Gate: 0 = update, 1 = hold (inhibits the difference neurons)
            self.gate = Node(size_in=1)
            self.diff.add_neuron_input()
            Connection(self.gate, self.diff.neuron_input,
                       transform=np.ones((n_total_neurons, 1)) * -10, synapse=None)

            # Reset: 1 = clear stored value to 0
            self.reset = Node(size_in=1)
            Connection(self.reset, self.mem.add_neuron_input(),
                       transform=np.ones((n_total_neurons, 1)) * -3, synapse=None)

        self.input = self.diff.input
        self.output = self.mem.output

#Below is an architecture implemented with the assistance from Claude Opus 5.5 for the simulated task.
#The architecture design was determined independently using the reinforcement learning example in the NengoFPGA documentation
#as a reference. The connections between the basal ganglia and thalamus were modified from the example code.

#Parameters
dim = 16 #item dimensions
neuron_per_dim = 50 #neurons per dimension in visual / IGM
theta = 0.7 #match criterion on this threshold
gain = 1.0  #k: how strongly similarity separates match vs no-match
wait_util = 0.5 #utility of "wait" (wins whenever no response is warranted; no stimulus is shown)
seed = 420 #For reproducibility purposes, because the "random" module is not really random

# Trial timing (seconds)
T_ITI, T_SAMPLE, T_DELAY, T_TEST, T_POST = 0.3, 0.4, 1.0, 0.5, 0.4 #Storing how long each sequence is in a trial
T_TRIAL = T_ITI + T_SAMPLE + T_DELAY + T_TEST + T_POST #A single trial duration is the sum of time it takes for each part


# Stimuli: unit vectors in pairs with controlled similarity (A_i, B_i)
rng = np.random.default_rng(seed)
q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
SIMS = [0.0, 0.3, 0.6, 0.9] #These are similarity values
items = {}
for i, s in enumerate(SIMS):
    a, orth = q[:, 2 * i], q[:, 2 * i + 1]
    items[f"A{i}"] = a
    items[f"B{i}"] = s * a + np.sqrt(1 - s ** 2) * orth   # cos(A_i, B_i) = s

# (sample, test) tuples Same item = match trial
TRIALS = [
    ("A0", "A0"),   #match
    ("A0", "B0"),   #non-match, similarity 0.0
    ("A1", "A1"),   #match
    ("A1", "B1"),   #non-match, similarity 0.3
    ("A2", "B2"),   #non-match, similarity 0.6
    ("A3", "B3"),   #non-match, similarity 0.9 (lure: above THETA)
]


def phase(t):
    """Return (trial index, phase name) at time t."""
    k = int(t // T_TRIAL)
    tt = t - k * T_TRIAL
    edges = np.cumsum([T_ITI, T_SAMPLE, T_DELAY, T_TEST, T_POST])
    names = ["iti", "sample", "delay", "test", "post"]
    return k, names[int(np.searchsorted(edges, tt, side="right"))]


def stimulus(t):
    k, ph = phase(t)
    if k >= len(TRIALS):
        return np.zeros(dim)
    if ph == "sample":
        return items[TRIALS[k][0]]
    if ph == "test":
        return items[TRIALS[k][1]]
    return np.zeros(dim)



#Model
model = nengo.Network(label="Delayed match-to-sample", seed=seed)
with model:
    #Input/perception
    stim = nengo.Node(stimulus, label="input")
    visual = EnsembleArray(neuron_per_dim, dim, label="visual")
    nengo.Connection(stim, visual.input)

    #Stimulus presence = squared length of the visual vector (neural)
    vis_sq = visual.add_output("sq", lambda x: x ** 2)
    presence = nengo.Ensemble(100, 1, radius=1.2, label="presence")
    nengo.Connection(vis_sq, presence, transform=np.ones((1, dim)))

    #Onset detector: fast minus slow copy of presence = brief pulse at onset
    onset = nengo.Ensemble(100, 1, label="onset")
    nengo.Connection(presence, onset, synapse=0.01)
    nengo.Connection(presence, onset, transform=-1, synapse=0.1)

    #Working memory
    igm = InputGatedMemory(n_neurons=neuron_per_dim, dimensions=dim)
    nengo.Connection(visual.output, igm.input)

    #Memory fill level = squared length of stored vector
    mem_sq = igm.mem.add_output("sq", lambda x: x ** 2)
    fill = nengo.Ensemble(100, 1, radius=1.2, label="fill")
    nengo.Connection(mem_sq, fill, transform=np.ones((1, dim)))

    #Decide-store controller
    #Trigger: a new stimulus appears AND memory is empty
    trigger = nengo.Ensemble(300, 2, radius=1.2, label="trigger")
    nengo.Connection(onset, trigger[0])
    nengo.Connection(fill, trigger[1])

    #Store latch: once triggered, keep storing while the stimulus is present.
    #(Prevents the gate from closing before the sample is fully encoded.)
    store = nengo.Ensemble(400, 2, radius=1.4, label="decide_store")
    nengo.Connection(trigger, store[0],
                     function=lambda x: 1.0 if (x[0] > 0.2 and x[1] < 0.5) else 0.0)
    nengo.Connection(presence, store[1])

    def store_fn(x):
        drive, pres = x
        return 1.0 if (drive > 0.5 and pres > 0.5) else 0.0

    store_out = nengo.Node(size_in=1, label="store")
    nengo.Connection(store, store_out, function=store_fn)
    nengo.Connection(store, store[0], function=store_fn, synapse=0.02)  # latch

    #Gate is held closed (1) by default; "store" pulls it open (0)
    gate_bias = nengo.Node(1.0, label="gate_bias")
    nengo.Connection(gate_bias, igm.gate)
    nengo.Connection(store_out, igm.gate, transform=-1)

    #Comparison (neural dot product: memory * current item)
    product = nengo.networks.Product(200, dim, label="comparison")
    nengo.Connection(igm.output, product.input_a)
    nengo.Connection(visual.output, product.input_b) #bypasses memory
    similarity = nengo.Ensemble(200, 1, radius=1.2, label="similarity")
    nengo.Connection(product.output, similarity, transform=np.ones((1, dim)))

    #Respond only during a test: stimulus present, not storing, memory holds something
    ok = nengo.Ensemble(400, 3, radius=1.5, label="respond_ok")
    nengo.Connection(presence, ok[0])
    nengo.Connection(store_out, ok[1])
    nengo.Connection(fill, ok[2])

    #Graded evidence -> utilities
    util = nengo.Ensemble(400, 2, radius=1.4, label="evidence")
    nengo.Connection(similarity, util[0])
    nengo.Connection(ok, util[1],
                     function=lambda x: 1.0 if (x[0] > 0.5 and x[1] < 0.5 and x[2] > 0.5) else 0.0)


    def utilities(x):
        sim, go = x
        if go < 0.5:
            return [0.0, 0.0]
        d = gain * (sim - theta)
        return [0.6 + d, 0.6 - d] #[match, no-match]

    #The basal ganglia and thalamus networks 
    #(BG decides on an action from multiple options, the thalamus inhibits the non-selected options)
    bg = nengo.networks.BasalGanglia(3)    # channels: 0 wait, 1 match, 2 no-match
    thal = nengo.networks.Thalamus(3)

    wait = nengo.Node(wait_util, label="wait") #Initialises a node with the utility value of the wait action
    nengo.Connection(wait, bg.input[0]) #connects the wait node to the first value stored in inputs
    nengo.Connection(util, bg.input[1:3], function=utilities)
    nengo.Connection(bg.output, thal.input) #The thalamus takes action based on what the basal ganglia decides

    #Decision: +1 match, -1 no-match, 0 wait
    decision = nengo.Ensemble(100, 1, label="decision")
    nengo.Connection(thal.output, decision, transform=[[0, 1, -1]])

    #Clearing memory after the trial
    onset_pos = nengo.Ensemble(100, 1, intercepts=nengo.dists.Uniform(0.1, 0.9),
                               encoders=nengo.dists.Choice([[1]]), label="onset_pos")
    nengo.Connection(onset, onset_pos)

    responded = nengo.Ensemble(200, 1, radius=1.4, label="responded")
    nengo.Connection(thal.output[1:3], responded, transform=[[1, 1]])
    nengo.Connection(responded, responded, synapse=0.05,
                     function=lambda x: 1.0 if x > 0.5 else 0.0)        # latch
    nengo.Connection(onset_pos, responded.neurons,                       # release
                     transform=-10 * np.ones((responded.n_neurons, 1)))

    #Resets when responded AND no stimulus on screen
    clear = nengo.Ensemble(400, 2, radius=1.4, label="clear")
    nengo.Connection(responded, clear[0])
    nengo.Connection(presence, clear[1])
    # Thresholded output: neurons fire only above 0.3, so reset is exactly 0 when off
    reset_cmd = nengo.Ensemble(100, 1, intercepts=nengo.dists.Uniform(0.3, 0.9),
                               encoders=nengo.dists.Choice([[1]]), label="reset_cmd")
    nengo.Connection(clear, reset_cmd,
                     function=lambda x: 1.0 if (x[0] > 0.5 and x[1] < 0.5) else 0.0)
    nengo.Connection(reset_cmd, igm.reset, transform=3)

    #Probes are nengo objects that enable measurement
    p_presence = nengo.Probe(presence, synapse=0.01)
    p_fill = nengo.Probe(fill, synapse=0.01)
    p_store = nengo.Probe(store_out, synapse=0.01)
    p_sim = nengo.Probe(similarity, synapse=0.01)
    p_thal = nengo.Probe(thal.output, synapse=0.01)
    p_dec = nengo.Probe(decision, synapse=0.01)
    p_spikes = nengo.Probe(igm.mem.ea_ensembles[0].neurons)

#Run, score and plot (skipped inside the Nengo GUI)
def score(sim):
    t = sim.trange()
    dec = sim.data[p_dec][:, 0]
    rows = []
    for k, (s, tst) in enumerate(TRIALS):
        start = k * T_TRIAL + T_ITI + T_SAMPLE + T_DELAY
        win = (t >= start) & (t < start + T_TEST + T_POST)
        idx = np.where(win & (np.abs(dec) > 0.5))[0]
        if len(idx):
            resp = "match" if dec[idx[0]] > 0 else "no-match"
            rt = t[idx[0]] - start
        else:
            resp, rt = "none", np.nan
        correct = "match" if s == tst else "no-match"
        cos = float(items[s] @ items[tst])
        rows.append((k, s, tst, cos, correct, resp, rt))
    return rows


if __name__ == "__main__" and "__page__" not in globals():
    import matplotlib.pyplot as plt

    with nengo.Simulator(model, seed=seed) as sim:
        sim.run(T_TRIAL * len(TRIALS))

    print(f"{'trial':>5} {'sample':>6} {'test':>5} {'cos':>5} {'correct':>9} {'response':>9} {'RT (s)':>7}")
    for k, s, tst, cos, cor, resp, rt in score(sim):
        mark = "ok" if cor == resp else "ERR"
        print(f"{k:>5} {s:>6} {tst:>5} {cos:>5.2f} {cor:>9} {resp:>9} {rt:>7.3f}  {mark}")

    t = sim.trange()
    fig, ax = plt.subplots(5, 1, figsize=(11, 10), sharex=True)
    ax[0].plot(t, sim.data[p_presence], label="stimulus presence")
    ax[0].plot(t, sim.data[p_store], label="store (gate open)")
    ax[0].legend(loc="upper right")
    ax[1].plot(t, sim.data[p_fill], label="memory fill")
    ax[1].legend(loc="upper right")
    ax[2].plot(t, sim.data[p_sim], label="similarity (memory * input)")
    ax[2].axhline(theta, ls="--", c="gray", label="criterion")
    ax[2].legend(loc="upper right")
    ax[3].plot(t, sim.data[p_thal])
    ax[3].legend(["wait", "match", "no-match"], loc="upper right")
    ax[3].set_ylabel("thalamus")
    ax[4].plot(t, sim.data[p_dec], c="k")
    ax[4].set_ylabel("decision")
    ax[4].set_xlabel("time (s)")
    for a in ax:
        for k in range(len(TRIALS)):
            t0 = k * T_TRIAL + T_ITI
            a.axvspan(t0, t0 + T_SAMPLE, color="tab:blue", alpha=0.08)
            a.axvspan(t0 + T_SAMPLE + T_DELAY, t0 + T_SAMPLE + T_DELAY + T_TEST,
                      color="tab:orange", alpha=0.08)
    ax[0].set_title("Blue = sample, orange = test")
    plt.tight_layout()
    plt.savefig("dms_results.png", dpi=110)
    plt.show()