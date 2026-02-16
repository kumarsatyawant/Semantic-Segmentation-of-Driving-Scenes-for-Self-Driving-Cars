#  Semantic Segmentation of Driving Scenes for Self Driving Cars

- We built and tested DeConvNet and U-Net networks for semantic segmentation of driving scene images for autonomous driving cars. 

- We have used subset of images from [Lyft Udacity Challenge dataset](https://www.kaggle.com/datasets/kumaresanmanickavelu/lyft-udacity-challenge) for training, validation and the testing purposes.


Networks:
------- 
<figure style="margin:0">
  <img src="figures/1_DeconvNet.jpg"
       alt="Schematic representation of the DeconvNet design"
       style="display:block; width:100%; height:auto;" />
  <figcaption style="text-align:center; margin-top:0.5em;">
    Fig. 1. The schematic representation of the DeconvNet design. The Image source is taken from
    <a href="https://openaccess.thecvf.com/content_iccv_2015/html/Noh_Learning_Deconvolution_Network_ICCV_2015_paper.html" target="_blank" rel="noopener noreferrer">
      Learning Deconvolution Network for Semantic Segmentation
    </a>.
  </figcaption>
</figure>


<figure style="margin:0">
  <img src="figures/2_UNet.png"
       alt="Schematic representation of the U-Net design"
       style="display:block; width:100%; height:auto;" />
  <figcaption style="text-align:center; margin-top:0.5em;">
    Fig. 2. The schematic representation of the U-Net design. The Image source is taken from
    <a href="https://link.springer.com/chapter/10.1007/978-3-319-24574-4_28" target="_blank" rel="noopener noreferrer">
      U-Net: Convolutional Networks for Biomedical Image Segmentation
    </a>.
  </figcaption>
</figure>

Results:
-------- 
Quantitative result of the models on validation dataset:


|      Model      | Pixel Accuracy (%) |
|-----------------|--------------------| 
|     DeconvNet   |       87.82        |
|      U-Net      |       93.20        |


<p align="center">
  <img src="figures/4_DeconvNet_Pixel_Acc.jpg" width="700" alt="Pixel accuracy" /><br/>
  Fig. 3. The plot for pixel accuracy for the DeconvNet model on the validation dataset.
</p>


<p align="center">
  <img src="figures/5_UNet_Pixel_Acc.jpg" width="700" alt="Pixel accuracy" /><br/>
  Fig. 4. The plot for pixel accuracy for the U-Net model on the validation dataset.
</p>



<figure style="margin:0">
  <img src="figures/3_Prediction_Results.jpg"
       alt="The qualitative prediction results"
       style="display:block; width:100%; height:auto;" />
  <figcaption style="text-align:center;">Fig. 5. The qualitative prediction results of the DeconvNet and the U-Net models on the test dataset.</figcaption>
</figure>


