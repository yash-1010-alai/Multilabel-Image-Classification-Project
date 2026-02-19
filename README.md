This project implements a deep learning–based multilabel image classification system using TensorFlow and transfer learning. The dataset consists of images stored in an images folder and their corresponding annotations provided in a labels.txt file. Each image can contain multiple attributes simultaneously, making this a multilabel classification problem. The label file includes four attributes per image, where a value of 1 indicates that the attribute is present, 0 indicates absence, and NA represents missing information for that attribute.



The project begins by reading and preprocessing the dataset. The annotation file is parsed to extract image names and their associated attributes. Missing attribute values are preserved and handled carefully rather than removing the corresponding images. Images are resized to 224×224 pixels, converted to RGB format, and normalized before being passed into the model. The dataset is then converted into a TensorFlow pipeline for efficient training.



For model development, MobileNetV2 pretrained on ImageNet is used as the base architecture. Instead of training from scratch, transfer learning is applied by loading the pretrained weights and adding a custom multilabel classification head. The final layer consists of four neurons with sigmoid activation, allowing independent probability predictions for each attribute. A masked binary cross-entropy loss function is implemented to ensure that missing attribute values do not affect training. The model is trained on the dataset and the learned weights are saved as multilabel\_model.h5.



During training, a loss curve is generated to visualize the learning process. The plot displays training loss on the y-axis and iteration number on the x-axis, with the title set to “Aimonk\_multilabel\_problem” as required. This graph helps monitor how the model improves over time.



An inference function is included to test the trained model. It takes an input image, applies the same preprocessing steps used during training, predicts attribute probabilities, and prints the list of attributes that exceed a defined threshold. This demonstrates the practical application of the multilabel classifier.



Overall, the project presents a complete pipeline for multilabel image classification using transfer learning, proper handling of missing labels, model training, visualization of learning behavior, and inference on new images.

