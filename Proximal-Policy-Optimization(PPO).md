# Proximal Policy Optimization(PPO)
## Overview
Here is the original paper of PPO: https://arxiv.org/pdf/1707.06347.pdf

The implementation here is somehow based on the Unity ML Agent's python implementation. https://github.com/Unity-Technologies/ml-agents



## Usage:
1. Define your environment and implement the interface IRLEnvironment.
2. Create your neural network for PPO.

```csharp
var network = new PPONetworkContinuousSimple(stateSize, actionSize, numOflayers, hiddenSize, DeviceDescriptor.GPUDevice(0),0.01f);
```

 - PPONetworkContinuousSimple is a simple dense neural network implementation. You can also implement your own network by inherit the abstract class ```public abstract class PPONetwork```.

3. Create a `PPOModel` using the neural network. `PPOModel` will add variables that are needed for training on top of your neural network. It also provides some helper functions for evaluation and so on.
```csharp
var model = new PPOModel(network);
```

4. Create the PPO trainer. The PPO `TrainerPPOSimple` is a helper class to train the PPO network. It helps step the environment and record the reward,states etc, and calculate the discounted advantage after each episode. 
```csharp
trainer = new TrainerPPOSimple(model, LearnerDefs.AdamLearner(learningRate), bufferSize, maxStepHorizon);
```
- The `buffersize` is the capacity of the buffer that records the data used in the trainer. It should be at least maxPossibleStepOfEachGame*numOfGamesToRunBeforeEachTrain. 
- The `maxStepHorizon` is the max steps of each game before calculate the discounted advantage. One game is to be end when this is reached.

5. Run the steps every loop until the game agent is winning the game. 
```csharp
        trainer.Step(environment);//step the environment using the trainer.
        bool reset = trainer.Record(environment);//record the information after the step, and return whether should reset the environment.
        //reset if yes
        if (reset)
        {
            environment.Reset();
            // if certain number of episodes' data is collected, start the train
            if (episodesThisTrain >= episodeToRunForEachTrain)
            {
                //train with all collected data.
                //the trainer will randomize the data's order and train using all of them with a minibatch size
                //and this process will be done for iterationForEachTrain times.
                trainer.TrainAllData(minibatch, iterationForEachTrain);
                print("Training Loss:" + trainer.LastLoss); //print the loss
                //clear the data
                trainer.ClearData();
                episodesThisTrain = 0;
            }

        }
```
