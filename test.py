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
      env = Game(df_test, lkbk=lkbk, max_game_len=10, init_idx=str_idx, run_mode='sequential')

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
      if str_idx >= (df_test.shape[0] - 2*lkbk):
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
