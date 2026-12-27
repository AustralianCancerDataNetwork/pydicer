"""RTSTRUCT output names and mask contents, using synthetic voxels only."""

from io import BytesIO

import SimpleITK as sitk

from pydicer.convert import rtstruct


def test_rtstruct_mask_filenames(monkeypatch, tmp_path):
    """Keep valid names even when an earlier name sanitizes to the same stem."""
    names = ["Lu|ng", "Lung", "Lung_1", "Lu/ng", "lung", "NUL", "|||", "CT?"]
    expected = [
        "Lung_2",
        "Lung",
        "Lung_1",
        "Lung_3",
        "lung_4",
        "_NUL",
        "Structure",
        "CT_1",
    ]
    image = sitk.Image([2, 2, 2], sitk.sitkUInt8)
    masks = [image + value for value in range(1, len(names) + 1)]

    monkeypatch.setattr(
        rtstruct, "transform_point_set_from_dicom_struct", lambda *_: (masks, names)
    )
    rtstruct.convert_rtstruct(
        image, BytesIO(), prefix="", output_dir=tmp_path, output_img="CT"
    )

    assert len(list(tmp_path.glob("*.nii.gz"))) == len(names) + 1
    for value, stem in enumerate(expected, 1):
        mask = sitk.ReadImage(str(tmp_path / f"{stem}.nii.gz"))
        assert mask[0, 0, 0] == value
    assert sitk.ReadImage(str(tmp_path / "CT.nii.gz"))[0, 0, 0] == 0
