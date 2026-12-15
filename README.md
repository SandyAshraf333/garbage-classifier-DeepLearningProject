# Garbage Classifier

**[Open the live demo](https://sandyashraf333.github.io/garbage-classifier-DeepLearningProject/)**

A small web demo that looks at a photo of a piece of waste and says which of
12 waste classes it belongs to. It runs completely in the browser with
TensorFlow.js, so there is no server and no photo is uploaded anywhere.

## What is in the repo

| File | What it is |
| --- | --- |
| `index.html` | The page: header, upload / camera tabs, result card, footer class list |
| `app.js` | All of the logic: loads the model, resizes the photo, runs the prediction, draws the result |
| `style.css` | The styling |
| `garbage_classification.ipynb` | The notebook that trains the three models and compares them: a plain fully connected network, a CNN from scratch, and MobileNetV2 transfer learning |
| `model/model.json` | The trained model, converted to the TensorFlow.js graph-model format |
| `model/group1-shard1of3.bin`, `shard2of3.bin`, `shard3of3.bin` | The model weights, split across three files |

## The model

The model is a MobileNetV2 transfer-learning model trained at 96 x 96 pixels.
It was trained in a notebook and then converted to TensorFlow.js, which is why
`app.js` loads it with `tf.loadGraphModel("model/model.json")`. The earlier
Flask version of the app is not part of this repo.

The model only knows these 12 classes:

    battery, biological, brown-glass, cardboard, clothes, green-glass,
    metal, paper, plastic, shoes, trash, white-glass

The preprocessing that MobileNetV2 expects is built into the exported model, so
`app.js` feeds it raw 0-255 pixel values. If the model's top class scores below
0.55, the page says "Not sure" instead of naming a class. That threshold is
just a UI choice, not a measure of how accurate the model is.

## The notebook

`garbage_classification.ipynb` trains and compares three models on the same
data: a plain fully connected network, a CNN from scratch, and MobileNetV2
transfer learning. It runs on a laptop CPU for a quick trial (`QUICK_RUN =
True`) or on Google Colab for the full run.

## Using the demo

Either open the published page:

    https://sandyashraf333.github.io/garbage-classifier-DeepLearningProject/

or run it locally. The browser has to fetch the model files, which will not
work from a `file://` address, so serve the folder over HTTP:

    python3 -m http.server 8000

then open <http://localhost:8000>. If you have Python 3 installed, that is the
only requirement; there is nothing to install for the page itself.

You can drag and drop a photo, pick a file (JPG, PNG or WEBP, up to 16 MB),
paste an image from the clipboard, or use the camera tab. Browsers only allow
the camera on `https` or on `localhost`, so the camera button needs the local
server or the published page.

## About

Built for the Deep Learning course at Minya National University.
