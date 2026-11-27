List of stuff that I need to remember mentioning in the survey:

- [x] weakness of NNs when handling tabular data - methods like trees or, I think, booosting work well there - see google's tabnet paper
- [x] something like tabnet though seems just way too heavy - adding attention layers
- [x] something like the "really well tuned regularizer cocktail" paper could work though
- [x] mention how they built an automated tool for that and how there is no way youre gonna do that
- [x] mention also that instictively there was regularization added. the problem was that it wasnt nearly enough
- [x] could also mention that  optimization methods for nns were known, but for classic ml not 
- [x] autogluon results validating the tabular speculation, along with my low performance mlp
- [x] images that show the difference between viewport and scene cap
- [ ] images and graphs that show the difference in GRVI between different times of day, existence of trees and fog
- [x] whatever chat GPT said about the samples and clustering and everything
- [x] whatever chat GPT said in general
- [x] need to also do feature engineering. explain how I started with as many as possible and i reduced them in the optimization stage
- [x] how my labels are noisy and regularization works well for them
- [x] adding more layers to an mlp didnt work, and i tried adamw and in vacuum: didnt work. but a 3 layer adamW-l2 did do somewhat well for 120 epochs. same process with 4 layers didnt perform as well
- [x] different shapes and rates of dropout dont seem to work
- [x] BN with though Worked! 
- [x] standard scaling + adamW + BN + L2 goat
- [x] Stochastic Weight Averaging and lookahead optimizer didnt appear much in the final implementaions, or at least as far as being mentioned in the paper goes. therefore i didnt touch them since i didnt know them too
- [x] shake-shake structural regularization could be a thing, but again, we are not trying to make something heavy (find reasons why ss is heavy)
- [x] skip-connection require custom implementation and relies on adding dropout, which didnt work well. did not want to spend time for that 
- [x] cosine and se dont do much for me either
- [x] shake-drop did not work
- [x] augmentation with noise didnt work with the BN+AdamW+L2+standard scaling alone
- [x] didnt work with cosine and se either
- [x] same for mixup w/out cosine and se
- [x] didnt work with them either. most probably the bn+L2+adamW+scaling wins
- [x] this one only worked really well for no trees, the rest struggled a bit
- [x] pruning no trees 0.2 0.4 surpassed original
- [x] it is suspected that several features are needless: specifically
	- sunRoll and camRoll remain constant all the time
	- camPitch technically remains the same. it has a small jittering but, it shoudlnt affect anything anyways
	- what is sunPitch anyways
- [x] Standard scaling can be included at the feature engineering part, along removing columns etc
- [ ] running the captum thing for notrees: 
	- Sunroll and camRoll are useless
	- surprisingly, cam Pitch affects the model more than cam Yaw. this is weird because camYaw is relevant to how the camera is positioned relatively to the sun. camera pitch shouldnt influence the model though
	- sunPitch also seems to influence the model by a lot while i dont thinnk it should. ill try to remove it
	- surprisingly low are: red illuminance, which is a lot lower than green illuminance, sunYaw, which again has to do with the relative position of the sun to the camera
- [ ] as expected, removing sun roll + cam roll did nothing
- [ ] removing sunPitch did result in a tiny 0.5% accuracy loss - that could even be attributed to bad initialization, but if it is about optimizing the model, sure?
- [ ] removing camPitch does actually hurt the accuracy by like 0.1 or 0.2
- [ ] removing camYaw had exactly the same effect
- [ ] this is probably good though? like, at least we get to see that the model is robust to the relative position of sun and camera?
- [ ] removing everything camera related and sun pitch and roll results in a 1.5% loss of accuracy which is not terrible
- [ ] removing everything sun related and cameraroll had just a 0.4  at worst? what are we even doing here
- [ ] removing everything sun and camera related results in nearly 2.3% drop of accuracy
- [ ] removing everything above and block index finally broke it, with a 3.825% drop in accuracy
- [ ] this makes sense, since removing blockIdx on its own caused the accuracy to drop to 4.714%
- [x] final decision: 2 models, normal and light. normal just removes the rolls, light removes everything sun and camera related
- [x] TensorRT was setup and ready
- [ ] tried random forests. currently sitting at 5.01% relative error on no trees. most influential hyper parameter seems to be n_features, which must remain at 1. the second is max depth. n bins affects a bit, but when sitting at 64 tis fine, no major problems. best model has 256. n_trees is not doing much. also, its funny how standard scaling doesnt do anything for this one lol
- [x] best achieved for rf (no trees, trees, notreesGT, treesGT):
	- 4.59%
	- 5.13%
	- 9.12%
	- 8%
- [x] for extra trees, for these datasets:
	- 4.25%
	- 5.22%
	- 6.85%
	- 5.37%
- [x] for xgboost
	- 3.57%
	- 3.78%
	- 6.946%
	- 5.7%
- [x] for lightGBM
- [x] shadows benchmark!! 14799 for GT:
	- RF = 7.95%
	- ET = 4.24%
	- XGB = 5.33%
	- LightGBM = 
- [x] shadows benchmark!! 14799 for normal:
	- RF = 8.585%
	- ET = 6.13%
	- XGB = 6.22%
- [x] returning to the MLP, the original model had an accuracy of 3.84% at  the notrees ds. Using the azimuth thing, the accuracy is 4.59%
- [x] for the combined, gt and gt-combined:
	- 7.37%
	- 10.81%
	- 14.42%
- [ ] in classical ml methods for the azimuth-notrees dataset:
	- RF = 4.795%
	- ET = 5.465%
	- XGB = 4.11%
- [ ] for the 3 other datasets, as mentioned above:
	- RF: 5.55% - 12.26% - 12.06%
	- ET: 8% - 12.23% - 13.16%
	- XGB: 4.7% - 10.89% - 9.94%
- [ ] make comparison between:
	- labels using avg(GRVI) and (avgG-avgR)/(avgG + avgR)
	- the same comparison in the input data
	- using instances where the soil is visible and instances where it was removed
- [ ] final resulting datasets, in the pre processing chapter:
	- not too overly engineered features
		1. notrees - dl
		2. notrees - gt
		3. trees - dl - aoi
		4. trees - dl - real
		5. trees - gt - aoi
		6. trees - gt - real
		7. 1. and 3. comb
		8. 1. and 4. comb
		9. 2. and 5. comb
		10. 2. and 6. comb
	- azimuth:
		- trees - gt - real
		- trees - dl - real
also check the deepseek mlp discussion for some things