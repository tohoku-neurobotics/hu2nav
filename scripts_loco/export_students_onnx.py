"""Export locomotion students to ONNX and check them against the PyTorch model.

The input is a stateless TorchScript student (logs/deploy/*/<name>_student_jit.pt), which maps
(obs[1,D], h[L,1,H], c[L,1,H]) -> (action, h, c), or a distillation checkpoint (model_N.pt with student_state_dict).
The ONNX copy keeps that interface: inputs obs, h_in, c_in; outputs actions, h_out, c_out (opset 17).
The check runs 20 steps with random observations in onnxruntime, carrying the LSTM state forward
(onnx.reference cannot be used: its LSTM does not produce the cell-state output).

Usage (pairs of TorchScript input and ONNX output):
    python scripts_loco/export_students_onnx.py walk_student_jit.pt walk_student.onnx [model_14999.pt student.onnx ...]
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch


class Student(torch.nn.Module):
    def __init__(self, rnn, mlp):
        super().__init__()
        self.rnn, self.mlp = rnn, mlp

    def forward(self, obs, h, c):
        y, (h_n, c_n) = self.rnn(obs.unsqueeze(0), (h, c))
        return self.mlp(y[0]), h_n, c_n


def zipfile_is_jit(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return any(n.endswith("/code/__torch__.py") or "/code/" in n for n in z.namelist())


def export(src, dst):
    ckpt = torch.load(src, map_location="cpu", weights_only=False) if not zipfile_is_jit(src) else None
    if ckpt is None:
        m = torch.jit.load(src).eval()
        sd = m.state_dict()
    else:  # rsl-rl student: rnn.rnn.* (LSTM), mlp.* (actor head), distribution.* (unused at inference)
        sd = {k.replace("rnn.rnn.", "rnn."): v for k, v in ckpt["student_state_dict"].items() if not k.startswith("distribution.")}
    obs_dim = sd["rnn.weight_ih_l0"].shape[1]
    hid = sd["rnn.weight_hh_l0"].shape[1]
    layers = sum(1 for k in sd if k.startswith("rnn.weight_ih_l"))

    # plain LSTM + MLP copy of the TorchScript student, scripted submodules cannot be traced by the ONNX exporter
    rnn = torch.nn.LSTM(obs_dim, hid, layers)
    rnn.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("rnn.")})
    # MLP: Linear layers at even indices with ELU in between (as in the RSL-RL actor)
    lin = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.")})
    mods = []
    for i in range(lin[-1] + 1):
        if i in lin:
            w = sd[f"mlp.{i}.weight"]
            mods.append(torch.nn.Linear(w.shape[1], w.shape[0]))
        else:
            mods.append(torch.nn.ELU())
    mlp = torch.nn.Sequential(*mods)
    mlp.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})

    obs, h, c = torch.zeros(1, obs_dim), torch.zeros(layers, 1, hid), torch.zeros(layers, 1, hid)
    torch.onnx.export(Student(rnn, mlp).eval(), (obs, h, c), dst, input_names=["obs", "h_in", "c_in"],
                      output_names=["actions", "h_out", "c_out"], opset_version=17, dynamo=False)
    if ckpt is not None:
        m = Student(rnn, mlp).eval()
    onnx.checker.check_model(onnx.load(dst))

    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    g = torch.Generator().manual_seed(0)
    err = 0.0
    for _ in range(20):  # roll the recurrent state forward and compare every step
        o = torch.randn(1, obs_dim, generator=g)
        with torch.no_grad():
            a_t, h_t, c_t = m(o, h, c)
        a_o, h_o, c_o = sess.run(None, {"obs": o.numpy(), "h_in": h.numpy(), "c_in": c.numpy()})
        err = max(err, np.abs(a_t.numpy() - a_o).max(), np.abs(h_t.numpy() - h_o).max(), np.abs(c_t.numpy() - c_o).max())
        h, c = h_t, c_t
    print(f"{dst}: obs {obs_dim}, lstm {layers}x{hid}, actions {a_t.shape[-1]}, max |torch - onnx| = {err:.2e}")


if __name__ == "__main__":
    if len(sys.argv) < 3 or len(sys.argv) % 2 == 0:
        sys.exit(__doc__)
    for src, dst in zip(sys.argv[1::2], sys.argv[2::2]):
        export(src, dst)
