import mrcfile
import numpy as np
import pandas as pd
import torch

MDL_REF_COLUMN = "ref"
MDL_ITEM_ID_COLUMN = "itemId"


def readImages(data: pd.DataFrame, device: torch.device | str = "cpu") -> torch.Tensor:
    """
    Reads a metadata DataFrame and returns the requested images as a tensor.

    Parameters
    ----------
    data: pd.DataFrame
        DataFrame containing the images metadata.
        Must contain the field `"image"` with a path to the location of each
        image in the image stack, in the format ``"index@path/to/stack.mrcs"``,
        with 1-based indices. Images can come from multiple stacks that
        share the same image dimensions.

    device: torch.device or str
        Device where the output tensors should be placed.

    Returns
    -------
    torch.Tensor
        Tensor of shape ``(n_images, height, width)`` on the specified device,
        containing the particle images in metadata row order.
    """
    imageNames = data["image"].astype(str)
    if imageNames.empty:
        raise ValueError("No particle images were requested.")

    references = imageNames.str.partition("@")
    references.columns = ["index", "separator", "path"]
    try:
        imageIndices = references["index"].map(int)
    except ValueError as exc:
        raise ValueError(f"Invalid particle image index: {exc}") from exc
    invalid = references["path"].eq("") | imageIndices.lt(1)
    if invalid.any():
        raise ValueError(
            f"Invalid particle image reference {imageNames[invalid].iloc[0]!r}: "
            "expected a 1-based index and a stack path."
        )

    indices = imageIndices.to_numpy()
    positionsByStack = references.groupby("path", sort=False).indices
    particlesNp = None
    for stackPath, positions in positionsByStack.items():
        stackIndices = indices[positions]
        # Materialize only the requested images while the stack is mapped.
        with mrcfile.mmap(stackPath, permissive=True, mode="r") as mrc:
            stack = mrc.data
            if stack.ndim == 2:
                stack = stack[np.newaxis, ...]
            maxIndex = stackIndices.max()
            if maxIndex > len(stack):
                raise ValueError(
                    f"Particle image index {maxIndex} exceeds the "
                    f"{len(stack)} images in stack {stackPath}."
                )
            selected = np.asarray(
                stack[stackIndices.astype(np.intp, copy=False) - 1], dtype=np.float32
            )

        if len(positionsByStack) == 1:
            particlesNp = selected
            break

        if particlesNp is None:
            particlesNp = np.empty(
                (len(imageNames), *selected.shape[1:]), dtype=np.float32
            )
        elif selected.shape[1:] != particlesNp.shape[1:]:
            raise ValueError(
                f"Stack {stackPath} has image shape {selected.shape[1:]}, "
                f"expected {particlesNp.shape[1:]}."
            )
        particlesNp[positions] = selected

    return torch.as_tensor(particlesNp, dtype=torch.float32, device=device)
