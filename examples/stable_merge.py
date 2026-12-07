"""Two synthetic face-touching labels, reconstructed at three connectivities."""
import numpy as np
from follicle_trust.instance_fidelity import native

labels = np.array([4, 7]).reshape(1, 1, 2)
result = native(labels)
assert result["counts"] == (1, 1, 1)
assert all(row["mergers"] == 1 for row in result["by_connectivity"].values())
print("Reference instances: 2; reconstructed counts (6, 18, 26): 1, 1, 1.")
