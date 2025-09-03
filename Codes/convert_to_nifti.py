import SimpleITK as sitk

# Path to the folder containing DICOM images
dicom_folder = "../data/sample_case/1A_sample1/1A_KJ/STD00001/SER00002"

# Read the DICOM series
reader = sitk.ImageSeriesReader()
series_IDs = reader.GetGDCMSeriesIDs(dicom_folder)
if not series_IDs:
    raise Exception("No DICOM series found in the folder.")
series_file_names = reader.GetGDCMSeriesFileNames(dicom_folder, series_IDs[0])
reader.SetFileNames(series_file_names)
image = reader.Execute()

# Save as NIfTI
sitk.WriteImage(image, "../data/output_data/1A_sample1/heart_ct.nii.gz")
print("Saved NIfTI file as heart_ct.nii.gz")