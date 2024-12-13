Here, I discuss some of the best practices and points to consider when one is embarking on experiments involving machine learning for predictive modelling in small molecule drug discovery.

# Perform basic sanitation and standardisation checks on data

Before using any data for predictive modelling, it is necessary to perform some basic sanitation and standardisation checks on it in the order as follows:

1. Remove rows with SMILES that cannot be parsed by RDKit (if the SMILES is unable to be rendered as a *mol* object).
2. Entries with multiple SMILES should be removed. This can be done by simply checking the presence of a dot (.). Many experimental property measurements are performed on the neutral, de-salted form of the molecule. Including salts in the training data could lead to inconsistencies with how the experimental data was measured and reported.
3. OPTIONAL: Depending upon the applicability domain, remove large molecules such as peptides and macrocycles using a simple MW threshold of ~1000.
4. Remove entries with unwanted chemical matter such as inorganics, reactive compounds, PAINS.
5. Remove duplicates based on unique inchi key. If the duplicate molecules have different assay readouts using the same protocol or are from the same lab, then these values can be averaged.
6. Convert regression values on exponential scale to their log values.
7. All stereochemistry must be removed and molecules should be achiral; this can be easily done by converting SMILES to their canonical forms. Removing stereochemical information simplifies the learning task for the machine learning model, as it does not need to account for the additional complexity introduced by stereoisomers. This can be particularly beneficial when working with limited training data or when the stereochemistry is not expected to significantly impact the property of interest.

# Avoiding Data Leakage

One of the key concerns is to how to validate the performance of a predictive model.

One would certainly expect a trained model to produce very good results on data that is similar to the training set. The issue of data leakage becomes a problem when a model that appears accurate on some benchmark dataset performs poorly on new data that are actually different from the training set; in other words, the model does not generalise, likely because it has not modelled the true relationship between the variables, but rather remembered hidden associations present in the data.

<aside>
<img src="/icons/report_red.svg" alt="/icons/report_red.svg" width="40px" /> With data leakage, the performance of a model will very likely be overestimated and not be representative of real-world performance on unseen data, which undermines user confidence in the model.

</aside>

Fortunately, there are python packages out there such as [`[splito](https://splito-docs.datamol.io/stable/index.html)`](https://splito-docs.datamol.io/stable/index.html) and [`[molpipeline](https://github.com/basf/MolPipeline/blob/main/notebooks/02_scaffold_split_with_custom_estimators.ipynb)`](https://github.com/basf/MolPipeline/blob/main/notebooks/02_scaffold_split_with_custom_estimators.ipynb) that can easily perform the task of scaffold-based splitting into train and test sets to avoid data leakage. The way to do that can be [[found here](https://www.notion.so/Train-Test-Splits-10be669a0a74803e926ffd33a9ada166?pvs=21)](https://www.notion.so/Train-Test-Splits-10be669a0a74803e926ffd33a9ada166?pvs=21).

According to [[Rich et al](https://doi.org/10.1021/acsmedchemlett.4c00290)](https://doi.org/10.1021/acsmedchemlett.4c00290) and [[Guo et al](https://arxiv.org/abs/2406.00873)](https://arxiv.org/abs/2406.00873) however, scaffold splitting can still overestimate how well a model will perform, as molecules with different chemical scaffolds can still be quite similar, leading to unrealistically high similarities between training and test sets.

Hence [[Rich et al](https://doi.org/10.1021/acsmedchemlett.4c00290)](https://doi.org/10.1021/acsmedchemlett.4c00290) suggests a temporal or time splitting of training and testing sets as time splits simulate real usage in which a model trained on all data up to a certain date is used prospectively.

According to [[Guo et al](https://arxiv.org/pdf/2406.00873)](https://arxiv.org/pdf/2406.00873) however, clustering splits are the best way to prevent leakages.

# Model training and re-training

![image (18).png](https://prod-files-secure.s3.us-west-2.amazonaws.com/30473599-d5e6-44ad-ad4f-bcd56f6f2585/93cc2388-1f61-4c96-8db1-c961c5edaab0/image_(18).png)

As per Rich et al, the following are the best ways to train models to get the most performance:

- Fine-tuned ADME models trained with combined local and global data perform better than those trained with local or global data alone. Ideally, models initially developed using a curated global datasets should then be fine-tuned by adding relevant project data.
    
    This is further confirmed by a separate study on 10 ADME assays and ~330K compounds by [[Di Lascio et al (2023)](https://pubs.acs.org/doi/10.1021/acs.molpharmaceut.2c00962)](https://pubs.acs.org/doi/10.1021/acs.molpharmaceut.2c00962) where global models consistantly outperformed local ones with a performance improvement between 3% and 25%.
    
- During any lead optimisation campaign, frequent model re-training with new SAR datasets boosts model performance while helping the models to adjust to activity cliffs. Such a process is termed as **transfer learning**.
    
    ![Using transfer learning to adapt a global model towards a specific local problem](https://prod-files-secure.s3.us-west-2.amazonaws.com/30473599-d5e6-44ad-ad4f-bcd56f6f2585/8b5a0109-e630-4498-9165-f1054b55055f/Screenshot_2024-12-06_at_08.51.08.png)
    
    Using transfer learning to adapt a global model towards a specific local problem
    

# Explainable AI for Interpretability of Models

It is usually the case that chemists want to know why a particular model is making a particular prediction (that is, what features of the input data the model is responding to and how) and why it works in some cases but not others. 

In other words, models should not only provide a predicted assay value but additional relevant information such as atom-level visualisations indicating important regions of the molecule for a given property.

<aside>
<img src="/icons/report_red.svg" alt="/icons/report_red.svg" width="40px" /> The ability to interpret a model depends on the machine learning method used and the input data. Interpretation is usually easier for non-neural network methods, as these have feature sets more amenable to direct meaningful interpretation and generally have fewer learnable parameters.

</aside>

- In the case of some other model types, say, a simple linear regression model, the parameter assigned to each input feature gives a direct indication of how that feature affects the prediction.
- If one is using fingerprints as features, it is possible to asses importance of atoms to a prediction using a fingerprint by masking the atoms. If the prediction with the "masked" atom is similar to the prediction with the original molecule, that atom has little impact on the prediction. On the other hand, if masking the atom makes a large change in the prediction,  that atom can be considered as important. The importance of atoms can then be projected on to the chemical structure.
- The low cost of training classical ML methods means that it is advisable to perform ablation studies, where the effect on performance of removing defined features of the input is measured. Ablation studies can reveal which features are most useful for the modelling task at hand, and are one way to possibly discover more robust, efficient and interpretable models.

# Classical Vs Deep learning methods

Drug discovery is a low data domain paradigm.

As a very rough guideline, when only small amounts of data (hundreds of or a few thousand examples) are available, one is essentially forced to use more traditional machine learning methods, as these are more likely to produce robust predictions.

When larger quantities are available (a few tens of thousands of data points), one can start to consider more highly parameterized models such as deep neural networks.

For a more robust discussion, refer to [[this post.](https://www.notion.so/Choosing-classical-ML-methods-for-property-prediction-02d8e59a1365480da473524f577ad7b4?pvs=21)](https://www.notion.so/Choosing-classical-ML-methods-for-property-prediction-02d8e59a1365480da473524f577ad7b4?pvs=21)

# Be wary of high performance accuracy on test sets

Claims of 98-99% accuracy are not uncommon in ML for cheminformatics. Usually, this is a sign of a problem with the model training process rather than an amazing breakthrough.

Overfitting of a model usually means that the model is starting to simply memorise features of the training set and thus starting to lose its ability to generalise to new data. 

Early stopping is a good way of preventing this, but other techniques can be used during training, such as **regularization** of the model or dropout techniques, where nodes in the network are randomly ignored to force the network to learn a more robust prediction strategy involving multiple nodes.