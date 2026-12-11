# Final report plan

## Outline

1. Intro
    * Introduce papers
    * Basic findings and motivations
        * Patching
        * Channel Independance
        * Self-supervised Ability
    * Overview of things we will show

2. Time Series Basics
    * Data Visualization
    * Name Datasets
        * Only explain the ones we use in the final report
    * Window Visualization
    * IMS vs DMS

3. Basic Approaches (could be a better title)
    * Potential spot to show how Nlinear beats a vanilla transformer
    * Distribution shift and RevIN

4. Patching
    * Animation of patchTST patches
    * Show problems patches fix + relation to embeddings
        * Show how singular data points are unhelpful
        * Show how patches reduce attention cost

5. Channel Independance 
    * Animation for patches with channel dependence
    * Show different attention costs
    * Explain how noise hurts channel dependence

6. Architecture (might place elsewhere)
    * Show architecture wit synthetic experiments
    * time dilation affects
    * RevIN ablations

7. Self-supervised
    * show how patchTST does self-supervised learning
    * connect benefits to BERT's
    * how it may not help in time-series as much as NLP

8. Conclusion
    * Recap of the findings and what we showed
    * Quick mention of other ideas
        * Patches with fixed time
        * What we didn't get to do

## Notes

This is rough outline so far. It is already long and I probably didn't cover most of what Ian did, so we can drop and replace some things.