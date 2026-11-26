"""
Step 2 - Radiomic feature extraction
------------------------------------
Code for: M. Dholey et al., "Ensemble Methods with [18F]FDG-PET/CT Radiomics in Breast Cancer
Response Prediction", PReMI 2023, LNCS 14301, Springer, pp. 369-379.
https://doi.org/10.1007/978-3-031-45170-6_38

Extracts radiomic features from the tumour region of each resampled image with PyRadiomics.
Filtered images: Laplacian of Gaussian, wavelet, square, square root, logarithm, exponential,
gradient, and 2D/3D local binary pattern. Feature classes: shape (2D/3D), first-order statistics,
GLCM, GLRLM, GLSZM, GLDM and NGTDM (all PyRadiomics defaults).
One row per patient is appended to saveCSVPATH (features, file name, class).
"""
import SimpleITK as sitk
import glob
import os
import numpy as np
import six
import matplotlib.pyplot as plt
from radiomics import imageoperations, featureextractor
from csv import writer


# NRRD format: Inside directory, each nrrd file indicates one patient's images series data (PET/CT)
ORGPATH = './output/image'
# NRRD format: Inside directory, each nrrd file indicates one patient's ground truth binary images series data
GTDIRPATH = './output/mask'

# Output CSV with one row of radiomic features per patient (input of Step 3)
saveCSVPATH = './output/result.csv'


def listPETCTGTPaths():
    paths = []
    gtfilsepath = glob.glob(GTDIRPATH + "/*.nrrd")
    for path in gtfilsepath:
        fname = os.path.basename(path)
        basename = os.path.splitext(fname)[0]
        exactbase = basename[:len(basename)-7]
        gtpath = path
        petpath = ORGPATH+'/'+exactbase+'_pet.nrrd'
        ctpath = ORGPATH + '/' + exactbase + '_ct.nrrd'
        p = [petpath,ctpath,gtpath,exactbase]
        paths.append(p)
    return paths

def read_nifti_dir(dir):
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

    # NOTE: sitk.WriteImage() without arguments raises an error; remove this line to run the script
    sitk.WriteImage()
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

def displaySlice(image, label):
    plt.figure(figsize=(20, 20))
    # First image
    plt.subplot(1, 2, 1)
    plt.imshow(sitk.GetArrayFromImage(image)[54, :, :], cmap="gray")
    plt.title("Breast")
    plt.subplot(1, 2, 2)
    plt.imshow(sitk.GetArrayFromImage(label)[54, :, :])
    plt.title("Segmentation")
    plt.show()

def appendCSVData(result):
    with open(saveCSVPATH, 'a+', newline='') as write_obj:
        # Create a writer object from csv module
        csv_writer = writer(write_obj)
        # Add contents of list as last row in the csv file
        csv_writer.writerow(result)
def appendCSVHeader(result):
    with open(saveCSVPATH, 'a+', newline='') as write_obj:
        # Create a writer object from csv module
        csv_writer = writer(write_obj)
        # Add contents of list as last row in the csv file
        csv_writer.writerow(result)


if __name__=="__main__":
    # PyRadiomics settings: intensity normalisation, bin width 20, LoG sigmas 1-5 mm, B-spline interpolation
    # First define the settings
    settings = {}
    settings['normalize'] = True
    settings['normalizeScale'] = 1
    settings['binWidth'] = 20
    settings['sigma'] = [1, 2, 3, 4, 5]
    settings['interpolator'] = sitk.sitkBSpline
    settings['resampledPixelSpacing'] = None  # [1,1,1]

    # Instantiate the extractor
    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)  # ** 'unpacks' the dictionary in the function call
    # Enable the nine filtered image types used in the paper
    extractor.enableImageTypeByName('LoG')
    extractor.enableImageTypeByName('Wavelet')
    extractor.enableImageTypeByName('Square')
    extractor.enableImageTypeByName('SquareRoot')
    extractor.enableImageTypeByName('Logarithm')
    extractor.enableImageTypeByName('Exponential')
    extractor.enableImageTypeByName('Gradient')
    extractor.enableImageTypeByName('LBP2D')
    extractor.enableImageTypeByName('LBP3D')

    print('Extraction parameters:\n\t', extractor.settings)
    print('Enabled filters:\n\t', extractor.enabledImagetypes)  # Still the default parameters
    print('Enabled features:\n\t', extractor.enabledFeatures)  # Still the default parameters

    filespaths = listPETCTGTPaths()
    fcount = 0
    for paths in filespaths:
        petDir = paths[0]
        ctDir = paths[1]
        petgtDir = paths[2]
        fname = paths[3]
        fcount = fcount+1
        print('*********************************************************')
        print('Processing for...{}/{}'.format(fcount,len(filespaths)))
        print('PET IMAGE:{}'.format(petDir))
        print('CT IMAGE:{}'.format(ctDir))
        print('GT IMAGE:{}'.format(petgtDir))
        print('FILE NAME:{}'.format(fname))

        pet_image = read_nrrd_file(petDir)
        ct_image = read_nrrd_file(ctDir)
        pet_gt_image = read_nrrd_file(petgtDir)

        #displayImgInfo(pet_image, 'PET')
        #displayImgInfo(ct_image, 'CT')
        #displayImgInfo(pet_gt_image, 'PET-GT')

        # Modality to extract: pet_image for PET features, ct_image for CT features
        image = pet_image
        label = pet_gt_image

        bb, correctedMask = imageoperations.checkMask(image, label)
        if correctedMask is not None:
            label = correctedMask
            print('Mask Corrected')
        #image, label = imageoperations.cropToTumorMask(image, label, bb)

        result = extractor.execute(image, label)

        #print('')
        #print('Calculated features')
        count = 0
        features = []
        headers = []
        for key, value in six.iteritems(result):
            #print('\t', key, ':', value)
            headers.append(key)
            features.append(value)
            count += 1
        print(count)
        headers.append('filename')
        headers.append('class')
        features.append(fname)
        # Class label placeholder; set the pCR / npCR label of each patient from the QIN-Breast response data
        features.append('pcr')
        if fcount == 1:
            appendCSVHeader(headers)
            appendCSVData(features)
        else:
            appendCSVData(features)

    print('Done')





