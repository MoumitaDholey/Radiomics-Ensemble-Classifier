"""
Step 1 - PET/CT/mask resampling
-------------------------------
Code for: M. Dholey et al., "Ensemble Methods with [18F]FDG-PET/CT Radiomics in Breast Cancer
Response Prediction", PReMI 2023, LNCS 14301, Springer, pp. 369-379.
https://doi.org/10.1007/978-3-031-45170-6_38

Reads the QIN-Breast PET (NRRD), CT (DICOM series) and PET tumour mask (NIfTI) of every
patient/visit, resamples them to a common grid and writes the images and masks as NRRD
files for radiomic feature extraction (Step 2).

Expected input layout:
  DICOMPATH/<patient>/<visit>/<...CTAC...>/   CT DICOM series
  DICOMPATH/<patient>/<visit>/<...PET...>/    PET series, including a .nrrd volume
  GTDIRPATH/<patient>/<visit>/<...PET...>/    tumour mask (.nii.gz), same relative path as the PET folder
Outputs: saveORGDIRPATH/<patient>_<visit>_{pet,ct}.nrrd and saveGTDIRPATH/<patient>_<visit>_pet-gt.nrrd
"""
# https://discourse.itk.org/t/resampling-pet-ct-and-binary-mask-images-to-resolution-1-1-1/2907
# https://gist.github.com/zivy/79d7ee0490faee1156c1277a78e4a4c4

import SimpleITK as sitk
import glob
import os
import numpy as np



# Input folders: QIN-Breast images and PET tumour masks
DICOMPATH = './data/QIN-BREAST'
GTDIRPATH = './data/QIN-GT_PET'
# Output folders for resampled images and masks (used by Step 2)
saveORGDIRPATH = './output/image'
saveGTDIRPATH = './output/mask'


# Collect [PET folder, PET .nrrd, CT folder, mask .nii.gz, output name] for every patient/visit
def listPETCTGTPaths():
    paths = []
    for d in os.listdir(DICOMPATH):
        dirname = d
        dirpath = os.path.join(DICOMPATH, dirname)
        for s in os.listdir(dirpath):
            subdirname = s
            subdirpath = os.path.join(dirpath, subdirname)
            ctdirpath = ''
            petdirpath = ''
            for i in os.listdir(subdirpath):
                foldername = i
                if 'CTAC' in foldername:
                    ctdirpath = os.path.join(subdirpath, foldername)
                if 'PET' in foldername:
                    petdirpath = os.path.join(subdirpath, foldername)
            print(petdirpath)
            petnrrddirpath = glob.glob(petdirpath + "/*.nrrd")[0]
            gtdirpath = petdirpath[len(DICOMPATH):]
            gtdirpath = GTDIRPATH + gtdirpath

            gtfilepath = glob.glob(gtdirpath + "/*.nii.gz")[0]
            filename = dirname+'_'+subdirname
            f = [petdirpath, petnrrddirpath, ctdirpath, gtfilepath, filename]
            paths.append(f)

    return paths


def read_dicom_dir(dir):
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dir)
    reader.SetFileNames(dicom_names)
    image = reader.Execute()
    return image

def read_nifti_file(dir):
    reader = sitk.ImageFileReader()
    reader.SetImageIO("NiftiImageIO")
    reader.SetFileName(dir)
    image = reader.Execute()
    return image

def read_nrrd_file(dir):
    reader = sitk.ImageFileReader()
    reader.SetImageIO("NrrdImageIO")
    reader.SetFileName(dir)
    image = reader.Execute()
    return image


def displayImgInfo(image, imgname):
    print('--------------------')
    size = image.GetSize()
    print(imgname+" Image size:", size[0], size[1], size[2])
    origin = image.GetOrigin()  # x, y, z
    spacing = image.GetSpacing()  # x, y, z
    print('Origin:', origin)
    print('Spacing:', spacing)
    print('--------------------')

def saveOrgImageSeries(img, iname):
    writer = sitk.ImageFileWriter()
    writer.SetFileName(saveORGDIRPATH+'/'+iname+'.nrrd')
    writer.Execute(img)

def saveGtImageSeries(img, iname):
    writer = sitk.ImageFileWriter()
    writer.SetFileName(saveGTDIRPATH+'/'+iname+'.nrrd')
    writer.Execute(img)


# Resample an image to 1/resize_factor of its size, keeping its physical extent (optional helper)
def downsamplePatient(patient_CT, resize_factor):
    original_CT = patient_CT
    dimension = original_CT.GetDimension()
    reference_physical_size = np.zeros(original_CT.GetDimension())
    reference_physical_size[:] = [(sz - 1) * spc if sz * spc > mx else mx for sz, spc, mx in
                                  zip(original_CT.GetSize(), original_CT.GetSpacing(), reference_physical_size)]

    reference_origin = original_CT.GetOrigin()
    reference_direction = original_CT.GetDirection()

    reference_size = [round(sz / resize_factor) for sz in original_CT.GetSize()]
    reference_spacing = [phys_sz / (sz - 1) for sz, phys_sz in zip(reference_size, reference_physical_size)]

    reference_image = sitk.Image(reference_size, original_CT.GetPixelIDValue())
    reference_image.SetOrigin(reference_origin)
    reference_image.SetSpacing(reference_spacing)
    reference_image.SetDirection(reference_direction)

    reference_center = np.array(
        reference_image.TransformContinuousIndexToPhysicalPoint(np.array(reference_image.GetSize()) / 2.0))

    transform = sitk.AffineTransform(dimension)
    transform.SetMatrix(original_CT.GetDirection())

    transform.SetTranslation(np.array(original_CT.GetOrigin()) - reference_origin)

    centering_transform = sitk.TranslationTransform(dimension)
    img_center = np.array(original_CT.TransformContinuousIndexToPhysicalPoint(np.array(original_CT.GetSize()) / 2.0))
    centering_transform.SetOffset(np.array(transform.GetInverse().TransformPoint(img_center) - reference_center))
    centered_transform = sitk.Transform(transform)
    centered_transform.AddTransform(centering_transform)

    # sitk.Show(sitk.Resample(original_CT, reference_image, centered_transform, sitk.sitkLinear, 0.0))

    return sitk.Resample(original_CT, reference_image, centered_transform, sitk.sitkLinear, 0.0)

if __name__=="__main__":

    filespaths = listPETCTGTPaths()
    for paths in filespaths:
        petDir = paths[0]
        petnrrdDir = paths[1]
        ctDir = paths[2]
        petgtDir = paths[3]
        fname = paths[4]
        print('*********************************************************')
        print('Processing for...')
        #print('PET IMAGE:{}'.format(petDir))
        print('PET IMAGE:{}'.format(petnrrdDir))
        print('CT IMAGE:{}'.format(ctDir))
        print('GT IMAGE:{}'.format(petgtDir))
        print('FILE NAME:{}'.format(fname))

        #pet_image = read_dicom_dir(petDir)
        pet_image = read_nrrd_file(petnrrdDir)
        ct_image = read_dicom_dir(ctDir)
        pet_gt_image = read_nifti_file(petgtDir)

        displayImgInfo(pet_image, 'PET')
        displayImgInfo(ct_image, 'CT')
        displayImgInfo(pet_gt_image, 'PET-GT')


        # Resampling of CT onto the PET grid (CT transformed to PET dimensions, as described in the paper)
        #ct_image_resampled = sitk.Resample(ct_image,pet_image)
        #displayImgInfo(ct_image_resampled, 'CT-RESAMPLED')

        # Active alternative: PET and mask resampled onto the CT grid
        pet_image_resampled = sitk.Resample(pet_image,ct_image)
        pet_gt_image_resampled = sitk.Resample(pet_gt_image, ct_image)
        displayImgInfo(pet_image_resampled, 'PET-RESAMPLED')
        displayImgInfo(pet_gt_image_resampled, 'PET-GT-RESAMPLED')



        # Resample PET, CT and mask to a common 256^3 reference grid with 1 mm spacing
        images_resampled = [pet_image_resampled, ct_image, pet_gt_image_resampled]

        dimension = images_resampled[1].GetDimension()
        print(dimension)
        reference_physical_size = np.zeros(dimension)
        for img in images_resampled:
            reference_physical_size[:] = [(sz - 1) * spc if sz * spc > mx else mx for sz, spc, mx in
                                          zip(img.GetSize(), img.GetSpacing(), reference_physical_size)]
        reference_origin = np.zeros(dimension)
        reference_direction = np.identity(dimension).flatten()
        reference_size_x = 256
        reference_spacing = [reference_physical_size[0] / (reference_size_x - 1)] * dimension
        reference_spacing = [1,1,1]
        #reference_size = [int(phys_sz / (spc) + 1) for phys_sz, spc in zip(reference_physical_size, reference_spacing)]

        #reference_origin = np.zeros(dimension)
        #reference_direction = np.identity(dimension).flatten()
        reference_size = [256]*dimension # Arbitrary sizes, smallest size that yields desired results.
        #reference_spacing = [ phys_sz/(sz-1) for sz,phys_sz in zip(reference_size, reference_physical_size) ]

        reference_image = sitk.Image(reference_size, images_resampled[0].GetPixelIDValue())
        reference_image.SetOrigin(reference_origin)
        reference_image.SetSpacing(reference_spacing)
        reference_image.SetDirection(reference_direction)
        reference_center = np.array(reference_image.TransformContinuousIndexToPhysicalPoint(np.array(reference_image.GetSize()) / 2.0))
        # Transform which maps from the reference_image to the current img with the translation mapping the image
        # origins to each other.
        transform = sitk.AffineTransform(dimension)
        transform.SetMatrix(img.GetDirection())
        transform.SetTranslation(np.array(img.GetOrigin()) - reference_origin)
        # Modify the transformation to align the centers of the original and reference image instead of their origins.
        centering_transform = sitk.TranslationTransform(dimension)
        img_center = np.array(img.TransformContinuousIndexToPhysicalPoint(np.array(img.GetSize()) / 2.0))
        centering_transform.SetOffset(np.array(transform.GetInverse().TransformPoint(img_center) - reference_center))
        centered_transform = sitk.CompositeTransform([transform, centering_transform])
        #centered_transform.AddTransform(centering_transform)
        # Set all the output image parameters
        resampler = sitk.ResampleImageFilter()
        resampler.SetReferenceImage(reference_image)
        resampler.SetDefaultPixelValue(img.GetPixelIDValue())
        resampler.SetTransform(centered_transform)
        resampler.SetSize(reference_image.GetSize())
        #resampler.SetOutputSpacing(reference_image.GetSpacing())
        #resampler.SetOutputOrigin(reference_image.GetOrigin())
        #resampler.SetOutputDirection(reference_image.GetDirection())
        resampler.SetInterpolator(sitk.sitkLinear)

        final_data = []
        for img in images_resampled:
            resampled_img = resampler.Execute(img)
            #resampled_img = downsamplePatient(img, 2)
            final_data.append(resampled_img)

        n_pet_image = final_data[0]
        n_ct_image = final_data[1]
        n_pet_gt_image = final_data[2]

        displayImgInfo(n_pet_image, 'NEW PET')
        displayImgInfo(n_ct_image, 'NEW CT')
        displayImgInfo(n_pet_gt_image, 'NEW PET-GT')

        # Save the outputs used by Step 2 (enable the variant that matches the resampling above)
        '''
        saveOrgImageSeries(pet_image, fname+'_pet')
        saveOrgImageSeries(ct_image_resampled, fname+'_ct')
        saveGtImageSeries(pet_gt_image, fname+'_pet-gt')
        '''

        #saveOrgImageSeries(pet_image_resampled, fname + '_pet')
        #saveOrgImageSeries(ct_image, fname + '_ct')
        #saveGtImageSeries(pet_gt_image_resampled, fname + '_pet-gt')
        # NOTE: 'break' stops after the first patient (debugging); remove it to process all patients
        break

    print('Done')