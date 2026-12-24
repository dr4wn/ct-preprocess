import numpy as np
import pytest
import SimpleITK as sitk
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from ctprep import read_volume
from conftest import SPACING, synthetic_ct


def write_dicom_series(
    arr,
    folder,
    spacing=SPACING,
    origin=(0.0, 0.0, 0.0),
    direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
    slope=1.0,
    intercept=0.0,
):
    """Write stored int16 pixels as one CT series with spatial/rescale tags."""
    folder.mkdir(parents=True)
    series_uid, study_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    x_axis = np.array(direction)[[0, 3, 6]]
    y_axis = np.array(direction)[[1, 4, 7]]
    z_axis = np.array(direction)[[2, 5, 8]]
    for i in range(arr.shape[0]):
        sop_uid = generate_uid()
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop_uid
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.Modality = "CT"
        ds.PatientName = "Synthetic^Fixture"
        ds.PatientID = "TEST"
        ds.Rows, ds.Columns = arr.shape[1:]
        ds.PixelSpacing = [spacing[1], spacing[0]]
        ds.SliceThickness = spacing[2]
        ds.SpacingBetweenSlices = spacing[2]
        position = np.asarray(origin) + i * spacing[2] * z_axis
        ds.ImagePositionPatient = position.tolist()
        ds.ImageOrientationPatient = [*x_axis, *y_axis]
        ds.InstanceNumber = i + 1
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
        ds.RescaleSlope = slope
        ds.RescaleIntercept = intercept
        ds.PixelData = arr[i].astype("<i2").tobytes()
        ds.save_as(folder / f"slice{i:03d}.dcm", enforce_file_format=True)


def test_reads_volume_file(case_files):
    img = read_volume(case_files / "1.img.nii.gz")
    assert img.GetSpacing() == pytest.approx(SPACING)


def test_reads_dicom_series_in_hu_and_preserves_orientation(tmp_path):
    stored = np.arange(4 * 8 * 9, dtype=np.int16).reshape(4, 8, 9)
    spacing = (0.7, 0.8, 1.25)
    origin = (12.5, -8.0, 30.0)
    direction = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    write_dicom_series(
        stored,
        tmp_path / "series",
        spacing,
        origin,
        direction,
        slope=2.0,
        intercept=-1024.0,
    )
    img = read_volume(tmp_path / "series")
    out = sitk.GetArrayFromImage(img)
    assert img.GetSize() == (9, 8, 4)
    assert img.GetSpacing() == pytest.approx(spacing)
    assert img.GetOrigin() == pytest.approx(origin)
    assert img.GetDirection() == pytest.approx(direction)
    assert out == pytest.approx(stored * 2.0 - 1024.0)


def test_empty_dir_raises(tmp_path):
    with pytest.raises(ValueError, match="no DICOM series"):
        read_volume(tmp_path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_volume(tmp_path / "nope.nii.gz")
