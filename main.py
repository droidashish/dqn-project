import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

import os
import csv
import gym
import argparse
import numpy as np
import pickle # try json
import random

# import pyvirtualdisplay
from livelossplot import PlotLosses
from collections import deque


# from dqn_agent import DQNAgent

import torch
import random
import numpy as np

import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import MinMaxScaler


from datetime import datetime, timedelta

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f'There are {torch.cuda.device_count()} GPU(s) available.')
    print('Device name:', torch.cuda.get_device_name(0))

else:
    print('No GPU available, using the CPU instead.')
    device = torch.device("cpu")

epsilon_0 = .001
num_actions = 4
epoch = 2
max_memory = 100

batch_size = 2
lkbk = 10
START_IDX = 4*lkbk
NUM_TRAIN_EPS = 50000 #1000 ## number training episodes to run
NUM_MEM_FILL_EPS = 10 #10 ## number of episodes to run to initialize the memory

DISCOUNT = 0.9 ## gamma used for computing return
#BATCHSIZE = 64 ## number of transitions to sample from replay buffer for each learn step
MEMORY_CAPACITY = 100 ## size of the memory buffer
UPDATE_FREQUENCY = 1000 ## number of interactions after which the target buffer is updated

EPS_MAX = 1.0 ## initial epsilon value
EPS_MIN = 0.1 ## final epsilon value
EPS_DECAY = 0.999 ## amount by which epsilon is decayed at each episode
LR = 0.00005 ## learning rate for the network
TRAIN_SEED = 12375

# try:
# df_all=pd.read_csv('/content/GOOGLE.csv',parse_dates=['Date'],index_col=0,skiprows=0,dayfirst=True)
# df_all=pd.read_csv('/content/TATAMOTORS.csv',parse_dates=['Date'],index_col=0,skiprows=0,dayfirst=True)
# df_all=pd.read_csv('/content/Crude_RL.csv',parse_dates=['Date'],index_col=0,skiprows=0,dayfirst=True)

df_all=pd.read_csv('/content/Gold_datemodified.csv',parse_dates=['Date'],skiprows=0,dayfirst=True)
df_all=df_all.loc[(df_all['Date'] >= '2012-01-03') & (df_all['Date'] <= '2018-12-28')]

train_test_predictions_df=pd.read_csv('/content/Gold Predicted With Date Assigned.csv',parse_dates=['Date'],skiprows=0,dayfirst=True)
train_test_predictions_df['Date']=pd.to_datetime(train_test_predictions_df['Date'],errors='coerce')

Sentiment_df=pd.read_csv('/content/gold_sentiments2.csv',parse_dates=['Date'],skiprows=0,dayfirst=True)
Sentiment_df.drop(columns=['Tweet'], axis=1, inplace=True)
Sentiment_df_avg=Sentiment_df.groupby(['Date']).mean()

print(Sentiment_df_avg.shape)

df_all=pd.merge(df_all,train_test_predictions_df,on='Date',how='inner')
df_all=pd.merge(df_all,Sentiment_df_avg,on='Date',how='inner')#mj

df_all.drop(columns=['Prices_Actual','Dateint','Unnamed: 0'], axis=1, inplace=True)
df_all.set_index('Date',inplace=True)

# df_all['Date']=pd.to_datetime(df_all['Date'])
# df_all.set_index('Date')
# df_all.drop('Date',axis=1,inplace=True)
# df=pd.read_csv('/content/GOOGLE.csv',parse_dates=True,index_col=0,skiprows=0)
# df=df_all.iloc[0:1500,:]

df_train=df_all.iloc[0:int(df_all.shape[0]*0.85)]
df_test=df_all.iloc[int(df_all.shape[0]*0.85):]
# except:
#   print('show me the error')
# create folder for storing the model and other files
results_basepath_train = "results/{}_epsmax{}_epsmin{}_epsdec{}_batchsize{}_treps{}_memeps{}".format(
                                                                                                'Trade',
                                                                                                EPS_MAX,
                                                                                                EPS_MIN,
                                                                                                EPS_DECAY,
                                                                                                batch_size,
                                                                                                NUM_TRAIN_EPS,
                                                                                                NUM_MEM_FILL_EPS)
os.makedirs(results_basepath_train, exist_ok=True)

#Game environment
env = Game(df_train, lkbk=lkbk, max_game_len=10,init_idx=START_IDX,run_mode='random')
env.observe()
k=env.state_len()

#DQN Agent

dqn_agent_train = DQNAgent(device,
                        k,
                        env.action_size,
                        discount=DISCOUNT,
                        eps_max=EPS_MAX,
                        eps_min=EPS_MIN,
                        eps_decay=EPS_DECAY,
                        memory_capacity=MEMORY_CAPACITY,
                        lr=LR,
                        train_mode=True)

# fill the memory

fill_memory(env, dqn_agent_train, NUM_MEM_FILL_EPS)

#Train the DQN Agent 
# Do the import from train.py

train(env, dqn_agent_train, NUM_TRAIN_EPS, NUM_MEM_FILL_EPS, UPDATE_FREQUENCY, batch_size, results_basepath_train, render=False)

seed=100
dqn_agent=dqn_agent_train
num_test_eps=2000
results_basepath=results_basepath_train

#Test the DQN Agent
# Do the import from test.py

test(env, dqn_agent_train, num_test_eps, seed, results_basepath, render=False)

# dqn_agent_test = DQNAgent(device,
#                         k,
#                         env.action_size,
#                         discount=DISCOUNT,


## More tests

def test(env, dqn_agent, num_test_eps, seed, results_basepath, render=True):
  dqn_agent.policy_net.eval() #to make run at evaluation mode
  step_cnt = 0
  reward_history= []
  portfolio_list_test=[]
  portfolio_start=10000
  liveloss= PlotLosses()
  logs={}
  str_idx=lkbk+2
  total_ret=0
  total_trade_instance=0
  curr_idx=0
  stoploss_per=10
  target_per=20
  numstock_trade=0

  for ep in range(num_test_eps):
      score = 0
      done = False
      step_length_test=0
      step_length_test_max=500
      env = Game(df_train, lkbk=lkbk, max_game_len=10, init_idx=str_idx, run_mode='sequential')

      state = env.observe()
      #state = env.reset()

      sell_flag=0
      trade_count_flag=0
      asset=0
      ret=0
      asset_rev=0
      total=0
      total_current=0

      while not done:
          if render:
              env.render()

          trade_flag=0
          action = dqn_agent.select_action(state)
          # print('episode',ep)
          next_state, reward, done, position, price, curr_idx, price_entry, trade_length, position_test = env.act(action)
          # print('episode',ep)
          print('action:',action,'position_test',position_test,'price_prev',price,'price_entry',price_entry, 'position', position, 'trade_length', trade_length, 'done', done, 'reward', reward )

          score += reward
          step_cnt += 1
          step_length_test += 1

          # print(type(price),price.shape)

          # price=scaler.inverse_transform(price.reshape(-1, 1))
          # price=price.reshape(-1)[0]
          # price=np.float64(price)

          # portfolio_current= reward*portfolio_start + portfolio_start
          # portfolio_list_test.append(portfolio_current)
          # portfolio_start=portfolio_current

          state=next_state

          # if step_length_test>=step_length_test_max:
          #   done=True
          # if done==False and position>0 and asset>0 and (price<=price_entry*(1-(stoploss_per/100)) or price>=price_entry*(1+(target_per/100))):
          #   done=True
          # if done==False and position<0 and asset<0 and (price>=price_entry*(1+(stoploss_per/100)) or price<=price_entry*(1-(target_per/100))):
          #   done=True

            # if position == 0:
            #   ret=0
            #   break

          if done == False:
            if position ==1 or position ==-1:
              trade_flag= 1
              trade_count_flag +=1

            # if trade_flag:
            #   asset += (position)*price

            if trade_flag and asset==0:
              if action<=1:
                numstock_trade=action+1
              elif action>=2 and action<=3:
                numstock_trade=(action+1-2)
              asset += numstock_trade*(position)*price

          elif done == True:
            position=(-1)*position  # To update position since not happening in update_action().
            # asset_rev = (position) * trade_count_flag * price
            asset_rev = numstock_trade*(position)*price
            total =   (asset + asset_rev)

            if asset == 0:
              ret = 0
            else:
              ret = (total/abs(asset))*(-1)
          print('numstock_trade',numstock_trade,'asset',asset)
          # print('episode: {},action: {},position: {},price: {},ret: {},total_ret: {},trade_count_flag: {}'.format(ep,action,position,price,ret,total_ret,trade_count_flag))
          print('episode:', ep, 'curr_idx', curr_idx,'ret',ret)
          # print('done',done,'asset',asset,'position',position, 'price',price)
          # print(type(price),price.shape)

      # portfolio_current= ret*portfolio_start + portfolio_start
      # portfolio_list_test.append(portfolio_current)
      # portfolio_start=portfolio_current

      total_current+= (-total)
      total_ret += np.sign(ret)
      total_trade_instance += trade_count_flag

      str_idx=curr_idx
      if str_idx >= (df_train.shape[0] - 2*lkbk):
        break
      reward_history.append(score)
      # print('Ep: {}, Score: {},total_ret: {},total_trade_instance: {}'.format(ep, score,total_ret,total_trade_instance))
      # print('step_count:',step_cnt)

      current_avg_score = np.mean(reward_history[:]) # moving average of last 100 episodes
      #logs['test avg score'] = current_avg_score
      # logs['portfolio update']=portfolio_start
      logs['portfolio update']=total_current
      # logs['total_ret']=total_ret
      logs['total_ret']=total_ret
      liveloss.update(logs)
      liveloss.send()

# also another one

test(env, dqn_agent_train, num_test_eps, seed, results_basepath, render=False)