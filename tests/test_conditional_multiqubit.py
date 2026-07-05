# PyZX - Python library for quantum circuit rewriting
#        and optimization using the ZX-calculus
# Copyright (C) 2018 - Aleks Kissinger and John van de Wetering

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#    http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import os
import sys
import unittest
from fractions import Fraction
from types import ModuleType
from typing import Optional

if __name__ == '__main__':
    sys.path.append('..')
    sys.path.append('.')
from pyzx.circuit import Circuit
from pyzx.circuit.gates import (
    CCZ,
    CNOT,
    CZ,
    HAD,
    NOT,
    SWAP,
    ConditionalGate,
)

np: Optional[ModuleType]
try:
    import numpy as np
except ImportError:
    np = None


MBU_AND_DAGGER_QASM = """
OPENQASM 2.0;
include "qelib1.inc";
qreg ctrl[2];
qreg anc[1];
creg m[1];
h anc[0];
measure anc[0] -> m[0];
if(m==1) cz ctrl[0],ctrl[1];
"""


@unittest.skipUnless(np, "numpy needs to be installed for this to run")
class TestConditionalMultiqubitIdentities(unittest.TestCase):
    """The rewrites must be exact unitary families in the condition bit."""

    def _substitute(self, decomposition, a):
        """Evaluate the condition: conditional gates become their inner gate
        (a=1) or drop out (a=0); unconditional gates pass through."""
        gates = []
        for gate in decomposition:
            if isinstance(gate, ConditionalGate):
                if a == 1:
                    gates.append(gate.inner_gate)
            else:
                gates.append(gate)
        return gates

    def test_identities_exact_both_branches(self):
        cases = [(CZ(0, 1), 2), (CNOT(0, 1), 2), (SWAP(0, 1), 2), (HAD(0), 1)]
        for inner, n_qubits in cases:
            decomposition = ConditionalGate('m', 1, inner, 1)._decompose_conditional()
            self.assertIsNotNone(decomposition, type(inner).__name__)
            for a in (0, 1):
                c = Circuit(n_qubits)
                c.gates = self._substitute(decomposition, a)
                ref = Circuit(n_qubits)
                ref.gates = [inner] if a == 1 else []
                self.assertTrue(
                    np.allclose(c.to_matrix(), ref.to_matrix()),
                    "branch a={} of conditional {} is not exact".format(
                        a, type(inner).__name__))

    def test_exact_types_only(self):
        """Subclasses like XCX(CZ) must not inherit the CZ rewrite."""
        from pyzx.circuit.gates import XCX
        cond = ConditionalGate('m', 1, XCX(0, 1), 1)
        self.assertIsNone(cond._decompose_conditional())


class TestConditionalMultiqubitToGraph(unittest.TestCase):
    def test_mbu_and_dagger_converts(self):
        """Gidney And-dagger: measure + classically-controlled CZ."""
        c = Circuit.from_qasm(MBU_AND_DAGGER_QASM)
        g = c.to_graph()
        phases = {str(g.phase(v)) for v in g.vertices()}
        self.assertTrue(any('m[0]' in p for p in phases),
                        "measurement outcome variable missing: {}".format(phases))
        self.assertTrue(
            any('1/2' in p and 'm[0]' in p for p in phases),
            "conditional-S correction phases missing: {}".format(phases))

    def test_conditional_hadamard_converts(self):
        qasm = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg m[1];
measure q[1] -> m[0];
if(m==1) h q[0];
"""
        g = Circuit.from_qasm(qasm).to_graph()
        self.assertTrue(any('m[0]' in str(g.phase(v)) for v in g.vertices()))

    def test_conditional_cnot_and_swap_convert(self):
        qasm = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg m[1];
measure q[2] -> m[0];
if(m==1) cx q[0],q[1];
if(m==1) swap q[0],q[1];
"""
        g = Circuit.from_qasm(qasm).to_graph()
        self.assertGreater(g.num_vertices(), 0)

    def test_unsupported_inner_gate_still_raises(self):
        qasm = """
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg m[1];
measure q[2] -> m[0];
if(m==1) ccz q[0],q[1],q[2];
"""
        with self.assertRaises(NotImplementedError):
            Circuit.from_qasm(qasm).to_graph()


if __name__ == '__main__':
    unittest.main()
