"""
Script containing the training and testing loop for DQNAgent
"""
import os
import csv
import gym
import argparse
import numpy as np
import pickle

# from dqn_agent import DQNAgent

import torch
#device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

num_actions=4

def fill_memory(env, dqn_agent, num_memory_fill_eps):
    """
    Function that performs a certain number of episodes of random interactions with the environment to populate the replay buffer
    Parameters
    ---
    env: gym.Env
        Instance of the environment used for training
    dqn_agent: DQNAgent
        Agent to be trained
    num_memory_fill_eps: int
        Number of episodes of interaction to be performed
    Returns
    ---
    none
    """

    for _ in range(num_memory_fill_eps):
        done = False
        state = env.observe() # get the current state
        while not done:
            #action = env.action_space.sample()
            action = np.random.randint(0, num_actions, size=1)[0]
            next_state, reward, done, position, price, curr_idx, price_entry,trade_length, position_test = env.act(action) # --> update_action()
            dqn_agent.memory.store(state=state,
                                action=action,
                                next_state=next_state,
                                reward=reward,
                                done=done)
    return next_state

def train(env, dqn_agent, num_train_eps, num_memory_fill_eps, update_frequency, batchsize, results_basepath, render=False):
    """
    Function to train the agent
    Parameters
    ---
    env: gym.Env
        Instance of the environment used for training
    dqn_agent: DQNAgent
        Agent to be trained
    num_train_eps: int
        Number of episodes of training to be performed
    num_memory_fill_eps: int
        Number of episodes of random interaction to be performed
    update_frequency: int
        Number of steps after which the target models must be updated
    batchsize: int
        Number of transitions to be sampled from the replay buffer to perform a learning step
    results_basepath: str
        Location where models and other result files are saved
    render: bool
        Whether to create a pop-up window display the interaction of the agent with the environment

    Returns
    ---
    none
    """
    # liveloss = PlotLosses()
    # logs = {}
    #fill_memory(env, dqn_agent, num_memory_fill_eps)
    print('Memory filled. Current capacity: ', len(dqn_agent.memory))

    reward_history = []
    epsilon_history = []

    step_cnt = 0
    best_score = -np.inf
    str_idx=lkbk*5+1#random chosen starting point
    portfolio_start=10000
    portfolio_list=[]
    portfolio_current=0
    action_list=[]
    position=0

    for ep_cnt in range(num_train_eps):
        # epsilon_history.append(dqn_agent.epsilon)
        # logs['train epsilon']=dqn_agent.epsilon
        step_length=0
        done = False
        ep_score = 0
        env = Game(df_train, lkbk=lkbk, max_game_len=10,init_idx=str_idx,run_mode='sequential')
        state = env.observe()
        # print('ep_cnt', ep_cnt)
        # print('num_train_eps',num_train_eps)

        while not done:
            if render:
                env.render()
            #print('asdadasdasdas',done)

            # if step_length==0:
            #   # action=random.randint(0,9)
            #   action = dqn_agent.select_action(state)
            #   action_flag=action
            # else:
            #   action = dqn_agent.select_action(state)

            action = dqn_agent.select_action(state)

            # if step_length==0 and position==0 and action==0:
            #   action=random.randint(1,10)

            next_state, reward, done, position, price, curr_idx, price_entry, trade_length, position_test = env.act(action)#step()

            # if done==True and trade_length==21:

            #   if action_flag<=4:
            #     action=action_flag+5
            #   elif action_flag>4 and action_flag <=9:
            #     action= action_flag-5

              # print('action',action)

            # if ep_cnt % 1==0:
              # print('ep_cnt:',ep_cnt,'Total Steps:',step_cnt)
              # print('Memory filled. Current capacity: ', len(dqn_agent.memory))
              # print('episode', ep_cnt, 'action:',action,'reward:', reward, 'step_length',step_length, 'trade_length',trade_length)

            if reward!=0:
              dqn_agent.memory.store(state=state, action=action, next_state=next_state, reward=reward, done=done)
              print('episode', ep_cnt, 'action:',action,'reward:', reward, 'step_length',step_length, 'trade_length',trade_length)

            dqn_agent.learn(batchsize=batchsize)
            action_list.append(step_cnt)

            # print(action)
            # print(next_state)
            #t.append(p)

            if step_cnt % update_frequency == 0:
                dqn_agent.update_target_net()

            state = next_state
            ep_score += reward
            step_cnt += 1
            step_length +=1

            #mj: added episode length as a condtion

            if curr_idx >= (df_train.shape[0]-lkbk):
              print('curr_idx condition executed')
              print('str_idx',str_idx)
              break

            # print('ep_cnt',ep_cnt, 'trade_length',trade_length)
            # print('step_cnt: {},action: {}'.format(step_cnt,action))
            # print('reward:', reward)
            # print('Memory filled. Current capacity: ', len(dqn_agent.memory))

            # portfolio_current= reward*portfolio_start + portfolio_start
            # portfolio_list.append(portfolio_current)
            # portfolio_start=portfolio_current

        #str_idx=env.curr_idx
        str_idx=random.randint((3*lkbk)+1, (df_train.shape[0]-(3*lkbk)-1))
        dqn_agent.update_epsilon()

        # if ep_cnt % 1==0:
        #   # print('ep_cnt:',ep_cnt,'Total Steps:',step_cnt)
        #   # print('Memory filled. Current capacity: ', len(dqn_agent.memory))
        #   print('episode', ep_cnt, 'action:',action,'reward:', reward, 'step_length',step_length, 'trade_length',trade_length)

        # return action_list
        # reward_history.append(ep_score)
        # current_avg_score = np.mean(reward_history) # moving average of last 100 episodes


        # print('Ep: {}, Total Steps: {}, Ep: Score: {}, Avg score: {}; Epsilon: {}'.format(ep_cnt,step_cnt, ep_score, current_avg_score, epsilon_history[-1]))
        # print('str_idx:',str_idx)

        # if current_avg_score >= best_score:
            # dqn_agent.save_model('{}/dqn_model'.format(results_basepath))
            # best_score = current_avg_score

        # logs['train avg score'] = current_avg_score
        # logs['portfolio update']=portfolio_start

        # reward and epsilon history tracked only when running locally, otherwise runs into memory issues with binder
        # if not BINDER_IN_USE:
        #     reward_history.append(ep_score)
        #     epsilon_history.append(logs['train epsilon'])

        # if current_avg_score >= best_score:
        #     dqn_agent.save_model('{}/dqn_model'.format(results_basepath))
        #     best_score = current_avg_score

        # update the plots in real-time
        # liveloss.update(logs)
        # liveloss.send()

    # store the reward and epsilon history that was tracked while running locally
    # if not BINDER_IN_USE:
    #     with open('{}/train_reward_history.pkl'.format(results_basepath), 'wb') as f:
    #         pickle.dump(reward_history, f)

    #     with open('{}/train_epsilon_history.pkl'.format(results_basepath), 'wb') as f:
    #         pickle.dump(epsilon_history, f)

    # with open('{}/train_reward_history.pkl'.format(results_basepath), 'wb') as f:
    #     pickle.dump(reward_history, f)

    # with open('{}/train_epsilon_history.pkl'.format(results_basepath), 'wb') as f:
    #     pickle.dump(epsilon_history, f)


