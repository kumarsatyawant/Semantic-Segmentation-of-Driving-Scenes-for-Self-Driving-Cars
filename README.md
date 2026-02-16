#  Semantic Segmentation of Driving Scenes for Self Driving Cars

- We built and tested DeConvNet and U-Net networks for semantic segmentation of driving scene images for autonomous driving cars. 

- We have used subset of images from [Lyft Udacity Challenge dataset](https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge) for training, validation and the testing purposes.


Networks:
------- 
![Network](figures/1_DeconvNet.jpg)  
Fig. 1. The schematic representation of the DeconvNet design. The Image source is taken from [Learning Deconvolution Network for Semantic Segmentation](https://openaccess.thecvf.com/content_iccv_2015/html/Noh_Learning_Deconvolution_Network_ICCV_2015_paper.html).

![Network](figures/2_UNet.png)  
Fig. 2. The schematic representation of the U-Net design. The Image source is taken from [U-Net: Convolutional Networks for Biomedical Image Segmentation](https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28).


Results:
-------- 
Quantitative result of the models on validation dataset:


|      Model      | Pixel Accuracy (%) |
|-----------------|--------------------| 
|     DeconvNet   |       87.82        |
|      U-Net      |       93.20        |


![Results](figures/4_DeconvNet_Pixel_Acc.jpg)
Fig. 3. The plot for pixel accuracy for the DeconvNet model on the validation dataset.

![Results](figures/5_UNet_Pixel_Acc.jpg)
Fig. 4. The plot for pixel accuracy for the U-Net model on the validation dataset.


![Results](figures/3_Prediction_Results.jpg)
Fig. 5. The qualitative prediction results of the DeconvNet and the U-Net models on the test dataset.





