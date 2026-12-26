"""Convert only the synthetic micro_16rank fixture to EP=8, MoE-TP=2."""

from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pack"))
from s16_pack import SafeTensorsFile, write_safetensors_file


def main(source: Path, dest: Path) -> None:
    dest.mkdir()
    dense = []
    experts = [[] for _ in range(16)]
    for path in source.glob("*.safetensors"):
        with SafeTensorsFile(path) as st:
            for name in st.tensors:
                meta, data = st.read_tensor_bytes(name)
                match = re.search(r"\.experts\.(\d+)\.(w[123])\.", name)
                if not match:
                    shape = meta.shape
                    if name.endswith(".A_log"):
                        # Simulate a padded physical head count.
                        assert shape == (16,)
                        shape, data = (32,), data + bytes(64)
                    dense.append((name, meta.dtype, shape, data))
                    continue
                rows, cols = meta.shape
                assert meta.dtype == "U8" and len(data) == rows * cols
                group = int(match[1]) // 2
                for half in range(2):
                    if match[2] == "w2":
                        shape = rows, cols // 2
                        lo = half * cols // 2
                        part = b"".join(data[i + lo : i + lo + cols // 2] for i in range(0, len(data), cols))
                    else:
                        shape = rows // 2, cols
                        lo = half * len(data) // 2
                        part = data[lo : lo + len(data) // 2]
                    experts[2 * group + half].append((name, meta.dtype, shape, part))
    write_safetensors_file(dest / "dense-n01.safetensors", dense)
    for rank, tensors in enumerate(experts):
        write_safetensors_file(dest / f"exp-n01-r{rank:02d}.safetensors", tensors)

    # Equal payload size with invalid W3 scale strides must fail before I/O.
    malformed = dest / "malformed"
    write_safetensors_file(malformed / "dense-n01.safetensors", dense)
    write_safetensors_file(malformed / "exp-n01-r00.safetensors", [
        (n, t, s[::-1] if n.endswith(".w3.weight_scale") else s, b)
        for n, t, s, b in experts[0]
    ])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
