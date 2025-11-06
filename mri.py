#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install opendatasets')


# In[41]:


import opendatasets as od
od.download("https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset/data")


# In[101]:


get_ipython().system('pip install imutils')


# In[103]:


import os
import random
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import seaborn as sns
from IPython.display import Image
import imutils


# In[43]:


get_ipython().system('pip install --upgrade --force-reinstall "numpy<2.0"')


# In[50]:


get_ipython().system('pip install --upgrade numpy pandas')


# In[51]:


get_ipython().system('pip install --upgrade --force-reinstall numpy')


# In[95]:


# First, install the OpenCV library
get_ipython().system('pip install opencv-python')

# Then import it
import cv2

# You can verify the installation was successful with:


# In[97]:


# Set folder path
folder_path = r"C:\Users\hp\Downloads\Tumour\test\glioma"

# List all image files
image_files = [f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png'))]

# Pick the first image
image_path = os.path.join(folder_path, image_files[0])

# Read the image
example_img = cv2.imread(image_path)

# Display the image inside the notebook using matplotlib
plt.imshow(cv2.cvtColor(example_img, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()


# In[109]:


import os


# In[113]:


import os

# Print current working directory
print("Current directory:", os.getcwd())

# Create directory in a location you know exists
# For example, in your home directory:
import pathlib
home_dir = str(pathlib.Path.home())
os.makedirs(os.path.join(home_dir, "Crop-Brain-MRI/glioma"), exist_ok=True)
os.makedirs(os.path.join(home_dir, "Crop-Brain-MRI/meningioma"), exist_ok=True)
os.makedirs(os.path.join(home_dir, "Crop-Brain-MRI/notumor"), exist_ok=True)
os.makedirs(os.path.join(home_dir, "Crop-Brain-MRI/pituitary"), exist_ok=True)


# In[5]:


import os


# In[11]:


import os
if not os.path.exists("C:/Users/HP/mri"):
    os.makedirs("C:/Users/HP/mri")


# In[21]:


os.mkdir("C:/Users/HP/mri")
os.mkdir("C:/Users/HP/mri/glioma")
os.mkdir("C:/Users/HP/mri/meningioma")
os.mkdir("C:/Users/HP/mri/notumor")
os.mkdir("C:/Users/HP/mri/pituitary")


# # Assistant
# The selected code creates a directory structure for organizing brain MRI images by tumor type. Here's a step-by-step explanation:
# 
# 1. `os.mkdir("/content/Crop-Brain-MRI/")` - Creates the main directory called "Crop-Brain-MRI" in the "/content" path.
# 
# 2. The next four lines create subdirectories within the main directory, each for a different brain condition:
#    - `os.mkdir("/content/Crop-Brain-MRI/glioma")` - Creates a directory for glioma tumor images
#    - `os.mkdir("/content/Crop-Brain-MRI/meningioma")` - Creates a directory for meningioma tumor images
#    - `os.mkdir("/content/Crop-Brain-MRI/notumor")` - Creates a directory for normal brain images (no tumor)
#    - `os.mkdir("/content/Crop-Brain-MRI/pituitary")` - Creates a directory for pituitary tumor images
# 
# This directory structure will be used to organize and store different categories of brain MRI images for analysis or machine learning purposes.

# In[57]:


train_dir = r"C:\Users\hp\Downloads\Tumour\train"
test_dir  = r"C:\Users\hp\Downloads\Tumour\test"

classes = os.listdir(train_dir)
print(classes)


# In[123]:


classes = os.listdir(r"C:\\Users\hp\Downloads\Tumour")


# In[61]:


classes


# In[129]:


filepath_dict = {}

# Make sure classes only contains directories, not files
classes = [item for item in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, item))]

for c in classes:
    filepath_dict[c] = list(map(lambda x: os.path.join(train_dir, c, x), os.listdir(os.path.join(train_dir, c))))


# In[125]:


filepath_dict  ={}

for c in classes:
      filepath_dict[c] = list(map(lambda x : train_dir + c + '/' + x, os.listdir(train_dir + c)))


# In[131]:


filepath_dict


# In[134]:


from tensorflow.keras.preprocessing.image import load_img

plt.figure(figsize = (17, 17))

index = 0

for c in classes:
  random.shuffle(filepath_dict[c])
  path_list = filepath_dict[c][:5]

  for i in range(1, 5):
    index +=1
    plt.subplot(4, 4,index)
    plt.imshow(load_img(path_list[i]))
    plt.title(c)


# In[29]:


import os

# FIXED path
your_dataset_path = r"C:\Users\HP\Downloads\Tumor"

No_images_per_class = []
Class_name = []

if os.path.exists(your_dataset_path):
    for i in os.listdir(your_dataset_path):
        train_class = os.listdir(os.path.join(your_dataset_path, i))
        No_images_per_class.append(len(train_class))
        Class_name.append(i)
        print(f"Number of images in {i} : {len(train_class)}")
else:
    print(f"The path '{your_dataset_path}' does not exist. Please provide a valid path.")


# In[19]:


No_images_per_class = []
Class_name = []
for i in os.listdir("C:\\Users\\HP\\Downloads\\Tumor\\train"):
  train_class = os.listdir(os.path.join("C:\\Users\HP\Downloads\Tumor\train", i))
  No_images_per_class.append(len(train_class))
  Class_name.append(i)
  print(f"Number of images in {i} : {len(train_class)}")


# In[35]:


import os

your_dataset_path = r"C:\Users\hp\Downloads\Tumour"

No_images_per_class = []
Class_name = []

for i in os.listdir(your_dataset_path):
    class_path = os.path.join(your_dataset_path, i)
    if os.path.isdir(class_path):   # ✅ only process folders
        train_class = os.listdir(class_path)
        No_images_per_class.append(len(train_class))
        Class_name.append(i)
        print(f"Number of images in {i} : {len(train_class)}")


# In[39]:


import os

No_images_per_class = []
Class_name = []

dataset_path = r"C:\Users\hp\Downloads\Tumour"

for i in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, i)
    
    if os.path.isdir(class_path):
        train_class = os.listdir(class_path)
        No_images_per_class.append(len(train_class))
        Class_name.append(i)
        print(f"Number of images in {i} : {len(train_class)}")
    else:
        print(f"Skipping file: {i}")


# In[41]:


import os

No_images_per_class = []
Class_name = []

dataset_path = r"C:\Users\hp\Downloads\Tumour"

for i in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, i)
    if os.path.isdir(class_path):
        train_class = os.listdir(class_path)
        No_images_per_class.append(len(train_class))
        Class_name.append(i)
        print(f"Number of images in {i} : {len(train_class)}")
    else:
        print(f"Skipping file: {i}")


# In[47]:


import numpy as np
print(np.__version__)


# In[51]:


pip install "numpy<2"


# In[ ]:





# In[5]:


import os
import matplotlib.pyplot as plt
import seaborn as sns

# Path to your dataset
dataset_path = r"C:\Users\hp\Downloads\Tumour"

# Count images per class
No_images_per_class = []
Class_name = []

for class_folder in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_folder)
    if os.path.isdir(class_path):  # ensure it's a folder
        image_count = len(os.listdir(class_path))
        No_images_per_class.append(image_count)
        Class_name.append(class_folder)

# Plot pie chart
plt.figure(figsize=(8, 8))
colors = sns.color_palette('pastel')
plt.pie(No_images_per_class, labels=Class_name, autopct="%1.1f%%", colors=colors)
plt.title("Distribution of Images per Class")
plt.show()


# In[11]:


def crop_image(image, plot=False):

  img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
  img_blur = cv2.GaussianBlur(img_gray, (5, 5), 0)
  img_thresh = cv2.threshold(img_blur, 45, 255, cv2.THRESH_BINARY)[1]
  img_thresh = cv2.erode(img_thresh, None, iterations = 2)
  img_thresh = cv2.dilate(img_thresh, None, iterations = 2)

  contours = cv2.findContours(img_thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

  contours = imutils.grab_contours(contours)

  c = max(contours, key = cv2.contourArea)

  extLeft = tuple(c[c[:, :, 0].argmin()])[0]
  extRight = tuple(c[c[:, :, 0].argmax()])[0]
  extTop = tuple(c[c[:, :, 1].argmin()])[0]
  extBottom = tuple(c[c[:, :, 1].argmax()])[0]

  new_img = image[extTop[1]: extBottom[1], extLeft[0]:extRight[0]]

  if plot:
    plt.figure(figsize = (15, 6))
    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.subplot(1, 2, 2)
    plt.imshow(new_img)
    plt.title("Cropped Image")
    plt.show()
  return new_img


# In[164]:


example_img = cv2.imread(r"C:\Users\HP\Downloads\Tumour/test/glioma/Te-glTr_0000.jpg")
cropped_imgs = crop_image(example_img, plot=True)


# In[ ]:


example_img = cv2.imread("/content/brain-tumor-mri-dataset/Training/meningioma/Tr-meTr_0000.jpg")
cropped_imgs = crop_image(example_img, plot=True)


# In[166]:


glioma = train_dir + 'glioma'
meningioma = train_dir + 'meningioma'
pituitary = train_dir + 'pituitary'
no_tumor = train_dir + 'notumor'
j = 0
for i in tqdm(os.listdir(glioma)):
  path = os.path.join(glioma , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Crop-Brain-MRI/glioma/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1


# In[174]:


j = 0
for i in tqdm(os.listdir(meningioma)):
  path = os.path.join(meningioma , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '# First, make sure to import os if not already imported
import os

# Replace this with the actual path to your dataset
your_dataset_path = "C:/Users/HP/Downloads/Tumour"  # Example path - change to your actual path

# Initialize lists if not already defined
No_images_per_class = []
Class_name = []

# Check if the path exists before trying to access it
if os.path.exists(your_dataset_path):
    for i in os.listdir(your_dataset_path):
        train_class = os.listdir(os.path.join(your_dataset_path, i))
        No_images_per_class.append(len(train_class))
        Class_name.append(i)
        print(f"Number of images in {i} : {len(train_class)}")
else:
    print(f"The path '{your_dataset_path}' does not exist. Please provide a valid path.")/meningioma/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1

j = 0
for i in tqdm(os.listdir(pituitary)):
  path = os.path.join(pituitary , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Crop-Brain-MRI/pituitary/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1

j = 0
for i in tqdm(os.listdir(no_tumor)):
  path = os.path.join(no_tumor , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Crop-Brain-MRI/notumor/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1


# In[170]:


len(os.listdir(glioma))


# In[172]:


test_glioma = test_dir + 'glioma'
test_meningioma = test_dir + 'meningioma'
test_pituitary = test_dir + 'pituitary'
test_no_tumor = test_dir + 'notumor'
j = 0
for i in tqdm(os.listdir(test_glioma)):
  path = os.path.join(test_glioma , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Test-Data/glioma/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1


# In[176]:


j = 0
for i in tqdm(os.listdir(meningioma)):
  path = os.path.join(meningioma , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Crop-Brain-MRI/meningioma/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1

j = 0
for i in tqdm(os.listdir(pituitary)):
  path = os.path.join(pituitary , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Crop-Brain-MRI/pituitary/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1

j = 0
for i in tqdm(os.listdir(no_tumor)):
  path = os.path.join(no_tumor , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Crop-Brain-MRI/notumor/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1


# In[178]:


len(os.listdir(glioma))


# In[ ]:


test_glioma = test_dir + 'glioma'
test_meningioma = test_dir + 'meningioma'
test_pituitary = test_dir + 'pituitary'
test_no_tumor = test_dir + 'notumor'
j = 0
for i in tqdm(os.listdir(test_glioma)):
  path = os.path.join(test_glioma , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Test-Data/glioma/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1


# In[ ]:


j = 0
for i in tqdm(os.listdir(test_meningioma)):
  path = os.path.join(test_meningioma , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Test-Data/meningioma/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1

j = 0
for i in tqdm(os.listdir(test_pituitary)):
  path = os.path.join(test_pituitary , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Test-Data/pituitary/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1

j = 0
for i in tqdm(os.listdir(test_no_tumor)):
  path = os.path.join(test_no_tumor , i)
  img = cv2.imread(path)
  img = crop_image(img, plot=False)
  if img is not None:
    img = cv2.resize(img, (240, 240))
    save_path = '/content/Test-Data/notumor/' + str(j) + '.jpg'
    cv2.imwrite(save_path, img)
    j = j + 1


# In[ ]:


0=from tensorflow.keras.preprocessing.image import ImageDataGenerator, array_to_img, img_to_array


# In[ ]:


datagen = ImageDataGenerator(rotation_range = 10,
                             height_shift_range = 0.2,
                             horizontal_flip = True,
                             validation_split = 0.2)

train_data = datagen.flow_from_directory('/content/Crop-Brain-MRI/',
                            target_size = (240, 240),
                            batch_size = 32,
                            class_mode = 'categorical', subset = 'training')

valid_data = datagen.flow_from_directory('/content/Crop-Brain-MRI/',
                            target_size = (240, 240),
                            batch_size = 32,
                            class_mode = 'categorical', subset = 'validation')

test_datagen = ImageDataGenerator()

test_data = datagen.flow_from_directory('/content/Test-Data/',
                            target_size = (240, 240),
                            class_mode = 'categorical', shuffle = False)


# In[180]:


train_data.class_indices


# In[182]:


test_data.class_indices


# In[184]:


sample_x, sample_y = next(train_data)

plt.figure(figsize = (12, 9))

for i in range(6):
  plt.subplot(2, 3, i+1)
  sample = array_to_img(sample_x[i])
  plt.axis('off')
  plt.grid(False)
  plt.imshow(sample)

plt.show()


# In[ ]:


import tensorflow as tf
from tensorflow.keras.applications import EfficientNetB1
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Flatten, Dense, Conv2D, Dropout, GlobalMaxPooling2D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau


# In[186]:


effenet  = EfficientNetB1(weights = 'imagenet', include_top = False, input_shape = (240, 240, 3))

model = effenet.output
model = GlobalMaxPooling2D()(model)
model = Dropout(0.5)(model)
model = Dense(4, activation="softmax")(model)
model = Model(inputs=effenet.input, outputs = model)
model.summary()


# In[188]:


model.compile(optimizer=Adam(learning_rate = 0.0001),
              loss = 'categorical_crossentropy',
              metrics = ['accuracy'])
checkpoint = ModelCheckpoint('model.keras', monitor = 'val_accuracy',
                save_best_only = True,
                mode = 'auto',
                verbose = 1)
earlystop = EarlyStopping(monitor = 'val_accuracy',
              patience = 5,
              mode = 'auto', verbose = 1)

reduce_lr = ReduceLROnPlateau(monitor = 'val_accuracy',
                  factor = 0.3,
                  patience = 2,
                  min_delta = 0.001,
                  mode = 'auto', verbose = 1)


# In[190]:


get_ipython().run_cell_magic('time', '', 'history = model.fit(train_data, epochs = 30, validation_data = valid_data,\n                    verbose = 1, callbacks = [checkpoint, earlystop, reduce_lr])\n')


# In[192]:


fig, ax = plt.subplots(1 , 2)
fig.set_size_inches(20, 8)

train_acc = history.history['accuracy']
train_loss = history.history['loss']

val_acc = history.history['val_accuracy']
val_loss = history.history['val_loss']


epochs = range(1, len(train_acc) + 1)

ax[0].plot(epochs, train_acc, 'g-o', label = 'Training Accuracy')
ax[0].plot(epochs, val_acc, 'y-o', label = 'Validation Accuracy')
ax[0].set_title('Model Training & Validation Accuracy')
ax[0].legend(loc = 'lower right')
ax[0].set_xlabel("Epochs")
ax[0].set_ylabel("Accuracy")

ax[1].plot(epochs, train_loss, 'g-o', label = 'Training loss')
ax[1].plot(epochs, val_loss, 'y-o', label = 'Validation loss')
ax[1].set_title('Model Training & Validation loss')
ax[1].legend()
ax[1].set_xlabel("Epochs")
ax[1].set_ylabel("Loss")
plt.show()


# In[194]:


model.evaluate(train_data)


# In[196]:


y_test = test_data.classes
y_test_hat = np.argmax(model.predict(test_data), axis = 1)


# In[198]:


from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix, classification_report


# In[200]:


cm = confusion_matrix(y_test, y_test_hat)
cm


# In[ ]:


test_data.class_indices


# In[ ]:


cm_display = ConfusionMatrixDisplay(confusion_matrix = cm, display_labels = ['glioma', 'meningioma', 'notumor', 'pituitary'])
cm_display.plot()
plt.show()


# In[202]:


print(classification_report(y_test, y_test_hat))


# In[ ]:


import PIL

CLASS_DICT = {0: 'glioma', 1: 'meningioma', 2: 'notumor', 3: 'pituitary'}

images = []
prediction = []
original = []

for i in os.listdir('/content/Test-Data'):
  for item in os.listdir(os.path.join('/content/Test-Data', i)):
    img = PIL.Image.open(os.path.join('/content/Test-Data', i, item))
    images.append(img)
    img = np.expand_dims(img, axis = 0)
    predict = model.predict(img)
    predict = np.argmax(predict)
    prediction.append(CLASS_DICT[predict])
    original.append(i)


# In[ ]:


score = accuracy_score(original, prediction)
score


# In[ ]:


fig = plt.figure(figsize = (20, 20))

for i in range(10):
  j = random.randint(0, len(images))
  fig.add_subplot(5, 2, i+1)
  plt.xlabel("Prediction : " + prediction[j] + "   Original:    " + original[j])
  plt.imshow(images[j])
fig.tight_layout()
plt.show()


# In[ ]:


import tensorflow as tf
last_conv_layer = next(x for x in model.layers[::-1] if isinstance(x, tf.keras.layers.Conv2D))
last_conv_layer.name


# In[204]:


import cv2
import numpy as np
from PIL import Image
import tensorflow as tf
import tensorflow.keras as K
import matplotlib.pyplot as plt
from skimage.transform import resize
from tensorflow.keras.models import Model


def VizGradCAM(model, image, interpolant=0.5, plot_results=True):
    """VizGradCAM - Displays GradCAM based on Keras / TensorFlow models
    using the gradients from the last convolutional layer. This function
    should work with all Keras Application listed here:
    https://keras.io/api/applications/

    Parameters:
    model (keras.model): Compiled Model with Weights Loaded
    image: Image to Perform Inference On
    plot_results (boolean): True - Function Plots using PLT
                            False - Returns Heatmap Array

    Returns:
    Heatmap Array?
    """
    # Sanity Check
    assert (
        interpolant > 0 and interpolant < 1
    ), "Heatmap Interpolation Must Be Between 0 - 1"

    last_conv_layer = next(
        x for x in model.layers[::-1] if isinstance(x, K.layers.Conv2D)
    )
    target_layer = model.get_layer(last_conv_layer.name)

    original_img = image
    img = np.expand_dims(original_img, axis=0)
    prediction = model.predict(img)

    # Obtain Prediction Index
    prediction_idx = np.argmax(prediction)

    # Compute Gradient of Top Predicted Class
    with tf.GradientTape() as tape:
        gradient_model = Model([model.inputs], [target_layer.output, model.output])
        conv2d_out, prediction = gradient_model(img)
        # Obtain the Prediction Loss
        loss = prediction[:, prediction_idx]

    # Gradient() computes the gradient using operations recorded
    # in context of this tape
    gradients = tape.gradient(loss, conv2d_out)

    # Obtain the Output from Shape [1 x H x W x CHANNEL] -> [H x W x CHANNEL]
    output = conv2d_out[0]

    # Obtain Depthwise Mean
    weights = tf.reduce_mean(gradients[0], axis=(0, 1))

    # Create a 7x7 Map for Aggregation
    activation_map = np.zeros(output.shape[0:2], dtype=np.float32)

    # Multiply Weights with Every Layer
    for idx, weight in enumerate(weights):
        activation_map += weight * output[:, :, idx]

    # Resize to Size of Image
    activation_map = cv2.resize(
        activation_map.numpy(), (original_img.shape[1], original_img.shape[0])
    )

    # Ensure No Negative Numbers
    activation_map = np.maximum(activation_map, 0)

    # Convert Class Activation Map to 0 - 255
    activation_map = (activation_map - activation_map.min()) / (
        activation_map.max() - activation_map.min()
    )
    activation_map = np.uint8(255 * activation_map)

    # Convert to Heatmap
    heatmap = cv2.applyColorMap(activation_map, cv2.COLORMAP_JET)

    # Superimpose Heatmap on Image Data
    original_img = np.uint8(
        (original_img - original_img.min())
        / (original_img.max() - original_img.min())
        * 255
    )

    cvt_heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Enlarge Plot
    plt.rcParams["figure.dpi"] = 100

    if plot_results == True:
        plt.imshow(
            np.uint8(original_img * interpolant + cvt_heatmap * (1 - interpolant))
        )
    else:
        return cvt_heatmap


# In[206]:


test_img = cv2.imread("/content/Test-Data/glioma/1.jpg")
VizGradCAM(model, img_to_array(test_img), plot_results=True)


# In[216]:


model.save("mri.h5")


# In[ ]:




