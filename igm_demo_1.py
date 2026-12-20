
# Source: Nengo's official GitHub: nengo/nengo/networks/workingmemory.py

import numpy as np
import nengo

from nengo.connection import Connection
from nengo.exceptions import ObsoleteError
from nengo.network import Network
from nengo.networks.ensemblearray import EnsembleArray
from nengo.node import Node


class InputGatedMemory(Network):
    # Setup parameters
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
        # Rejecting old arguments
        if "net" in kwargs:
            raise ObsoleteError("The 'net' argument is no longer supported.")
        kwargs.setdefault("label", "Input gated memory")

        # Initializing object as Nengo network
        super().__init__(**kwargs)

        if difference_synapse is None:
            difference_synapse = recurrent_synapse

        n_total_neurons = n_neurons * dimensions

        with self:
            # Integrator to store value
            self.mem = EnsembleArray(n_neurons, dimensions, label="mem")

            # Forming recurrent loop
            Connection(
                self.mem.output,
                self.mem.input,
                transform=feedback,
                synapse=recurrent_synapse,
            )

            # Calculate difference between stored value and input
            self.diff = EnsembleArray(n_neurons, dimensions, label="diff")

            Connection(self.mem.output, self.diff.input, transform=-1)

            # Feed difference into memory integrator
            Connection(
                self.diff.output,
                self.mem.input,
                transform=difference_gain,
                synapse=difference_synapse,
            )

            # Gate difference (if gate==0, update stored value,
            # otherwise retain stored value)
            self.gate = Node(size_in=1)
            self.diff.add_neuron_input()

            # Sends gate signal to every neuron, creates inhibitory current, blocks from updating memory
            Connection(
                self.gate,
                self.diff.neuron_input,
                transform=np.ones((n_total_neurons, 1)) * -10,
                synapse=None,
            )

            # Reset input (if reset=1, remove all values, and set to 0)
            # Clears stored memory back to zero
            self.reset = Node(size_in=1)
            Connection(
                self.reset,
                self.mem.add_neuron_input(),
                transform=np.ones((n_total_neurons, 1)) * -3,
                synapse=None,
            )

        self.input = self.diff.input
        self.output = self.mem.output


# Demo Code from Gemini

# Creating network
with nengo.Network() as model:
    igm = InputGatedMemory(n_neurons=100, dimensions=1)

    # Stimulus node (value being fed for memory to store)
    stim = nengo.Node(lambda t: 0.8 if t < 1.0 else -0.5, label="input")

    # Gate signal node (gate = 0, gate = 1)
    gate_sig = nengo.Node(lambda t: 1.0 if 1.0 <= t < 2.5 else 0.0, label="gate")

    # Reset control node (reset = 0, reset = 1)
    reset_sig = nengo.Node(lambda t: 1.0 if 2.5 <= t < 3.5 else 0.0, label="reset")

    # Wiring nodes to module's main input/gate/reset ports
    nengo.Connection(stim, igm.input)
    nengo.Connection(gate_sig, igm.gate)
    nengo.Connection(reset_sig, igm.reset)

# Simulation Timeline

# 0-1 Seconds: igm.gate receives 0 from gate_sig, gate = 0 (no inhibition) and allows memory to update towards new input
# 1-2.5 Seconds: igm.gate receives 1 from gate_sig, gate = 1 (releases inhibitory current) blocking from updating the stored value
# 2.5-3.5 Seconds: reset_signal outputs 1.0, triggering a reset and wiping out the stored value back to zero

