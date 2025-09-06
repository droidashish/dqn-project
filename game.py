class Game(object):
    '''This is the game. It starts, then takes an action (buy or sell) at some point and finally the reverse
    action, at which point it is game over. This is where the reward is given. The state consists of a vector
    with different bar sizes for OLHC. They are just concatenated.
    lkbk: determines how many bars to use - larger lkbk - bigger state
    '''
    def __init__(self, df, lkbk, max_game_len=100, run_mode='sequential', init_idx=None):#correct df nomincelature
        self.df = df
        self.lkbk = lkbk
        self.max_game_len = max_game_len
        self.state_size=1
        self.action_size=4
        self.is_over = False
        self.reward = 0
        self.run_mode =  run_mode
        self.pnl_sum = 0
        self.prev_price= 0
        self.flag= 0
        self.numstock=0

        if run_mode == 'sequential' and init_idx == None:
            print('------No init_idx set for "sequential": stopping------')
            return
        else:
            self.init_idx = init_idx

        self.reset()

    def _update_state(self, action):
        # print('pppp',self.position)
        # print('action',action)
        '''Here we update our state'''
        self.position_test= self.position
        self.prev_price = self.df['Close'][self.curr_idx]
        self.prev_idx=self.curr_idx
        self.curr_idx += 1

        self.curr_time = self.df.index[self.curr_idx]
        self.curr_price = self.df['Close'][self.curr_idx]
        self.pnl = (-self.entry + self.curr_price)*self.position/self.entry  #MJ2: where is it getting used ?
        self._assemble_state()#MJ1:reset if proper lookback state is not found
        _k = list(map(float,str(self.curr_time.time()).split(':')[:2]))
        self._time_of_day = (_k[0]*60 + _k[1])/(24*60)
        self._day_of_week  = self.curr_time.weekday()/6
        # self.norm_epoch = (self.df.index[self.curr_idx]-self.df.index[0]).total_seconds()/self.t_in_secs

        '''This is where we define our policy and update our position'''
        self.flag= self.prev_price - self.curr_price

        if action==100:
          self.trade_len = 0
        else:
          self.trade_len = self.curr_idx - self.start_idx




        # if self.trade_len >=3 and self.position==0 and action==0:
        #   action= random.randint(1,2)
        #   action= 1

        if self.trade_len <=500:
          if action == 100 and self.position == 0:#100 is false indicator MJ
            # self.reward = -0.013/8
            pass  # Half Average return - Google. To Ensure trade rather than pass

          # elif action == 0 and self.position == 1:
          #   ind=self.curr_price - self.entry
          #   if ind > 0:
          #     self.reward= -(self._get_reward())/1 # To penalise not closing a profitable trade.
          #   else:
          #     self.reward=0

          # elif action == 0 and self.position == -1:
          #   ind=self.curr_price - self.entry
          #   if ind > 0:
          #     self.reward= 0   # To penalise not closing a profitable trade.
          #   else:
          #     self.reward= -(self._get_reward())/1

          elif action >= 2 and action <= 3:
              if self.position == -1:
                  self.is_over = True
                  self._get_reward()
                  self.trade_len = self.curr_idx - self.start_idx

              elif self.position == 0:
                  self.numstock=(action+1-2) #mj
                  self.position = 1
                  # self.entry = self.curr_price
                  self.entry = self.prev_price
                  # self.start_idx = self.curr_idx
                  self.start_idx = self.prev_idx
              else:
                  pass

          elif action >= 0 and action <= 1:
              if self.position == 1:
                  self.is_over = True
                  self._get_reward()
                  self.trade_len = self.curr_idx - self.start_idx

              elif self.position == 0:
                  self.numstock=action+1 #mj
                  self.position = -1
                  # self.entry = self.curr_price
                  self.entry = self.prev_price
                  # self.start_idx = self.curr_idx
                  self.start_idx = self.prev_idx
              else:
                  pass
        else:
          self.is_over = True
          if self.position==0:
            self.reward =0
          else:
            self._get_reward()

        # print('pppp2',self.position)

        # if self.flag >= 0 and action==2:
        #   self.reward = -(self.flag / self.prev_price)

        # if self.flag >= 0 and action==1:
        #   self.reward = self.flag / self.prev_price

        # if self.flag <= 0 and action==2:
        #   self.reward = -(self.flag / self.prev_price)

        # if self.flag <= 0 and action==1:
        #   self.reward = (self.flag / self.prev_price)

        # if action==0:
        #   self.reward=0


    def _assemble_state(self):
        '''Here we can add other things such as indicators and times'''
        self._get_last_N_timebars()
        #bars = [self.last5m,self.last1h,self.last1d]
        bars=self.last1d['close']
        bars_predicted=self.last1d_predicted['close']
        bars_sentiments=self.last1d_sentiments['close']
        # bars_predicted=self.last1d_predicted['Prices_Predicted']
        # self.state = np.array(bars)
        self.state = np.concatenate((np.array(bars),np.array(bars_predicted),np.array(bars_sentiments)),axis=0)

        sma1 = talib.SMA(self.last1d['close'],self.lkbk-1)[-1]
        sma2 = talib.SMA(self.last1d['close'],self.lkbk-8)[-1]
        self.state = np.append(self.state,(sma1-sma2)/sma2)
        self.state = np.append(self.state,sma1)
        self.state = np.append(self.state,talib.RSI(self.last1d['close'],self.lkbk-1)[-1])
        self.state = np.append(self.state,talib.MOM(self.last1d['close'],self.lkbk-1)[-1])
        self.state_size=len(np.array(bars))
        # candles = {j:{k:np.array([]) for k in ['open','high','low','close']} for j in range(len(bars))}
        # for j,bar in enumerate(bars):
        #     for col in ['open','high','low','close']:
        #         candles[j][col] = np.asarray(bar[col])
                #state += (list(np.asarray(bar[col]))[-10:])

        #self.state = np.array([])
        #self.state = np.append(self.state,state)
        # self.state = np.append(self.state,self.position)
        # self.state = np.append(self.state,np.sign(self.pnl_sum))
        # self.state = np.append(self.state,self._time_of_day)
        # self.state = np.append(self.state,self._day_of_week)

        # for c in candles:
        #   sma1 = talib.SMA(last1d['close'],self.lkbk-1)[-1]
        #   sma2 = talib.SMA(last1d['close'],self.lkbk-8)[-1]
        #   self.state = np.append(self.state,(sma1-sma2)/sma2)
        #   self.state = np.append(self.state,sma1)
        #   self.state = np.append(self.state,talib.RSI(last1d['close'],self.lkbk-1)[-1])
        #   self.state = np.append(self.state,talib.MOM(last1d['close'],self.lkbk-1)[-1])
          #self.state = np.append(self.state,talib.MACD(candles[c]['close'],fastperiod=11, slowperiod=22, signalperiod=9)[0][0])
          # self.state = np.append(self.state,talib.BOP(last1d['open'],
          #                                 last1d['high'],
          #                                 candles[c]['low'],
          #                                 candles[c]['close'])[-1])
          #self.state = np.append(self.state,talib.ADXR(candles[c]['high'],
          #                               candles[c]['low'],
          #                               candles[c]['close'],
          #                               self.lkbk-3)[-1])
          #self.state = np.append(self.state,talib.STOCH(candles[c]['high'],
          #                               candles[c]['low'],
          #                               candles[c]['close'],5,3,0,3,0)[-1][0])
          # self.state = np.append(self.state,talib.AROONOSC(candles[c]['high'],
          #                                 candles[c]['low'],
          #                                 self.lkbk-3)[-1])


            #except: print(traceback.format_exc())
        # #print('-->',self.state)
        # self.state = (np.array(self.state)-np.mean(self.state))/np.std(self.state)

    def _get_last_N_timebars(self):
        '''The lengths of the time windows are currently hardcoded.'''
        # TODO: find better way to calculate window lengths
        # wdw5m = 9
        # wdw1h = np.ceil(self.lkbk*15/24.)
        wdw1d = np.ceil(self.lkbk+int((self.lkbk/7)*10))
        lkfw= int(self.lkbk/2)

        #self.last5m = self.df[self.curr_time-timedelta(wdw5m):self.curr_time].iloc[-self.lkbk:]
        #self.last1h = self.bars1h[self.curr_time-timedelta(wdw1h):self.curr_time].iloc[-self.lkbk:]
        self.last1d= self.bars1d[self.curr_time-timedelta(wdw1d):self.curr_time].iloc[-self.lkbk:]#[-self.lkbk:]
        self.last1d_predicted= self.bars1d_predicted[self.curr_time:self.curr_time+timedelta(wdw1d)].iloc[:lkfw]#assuming forward time same as lookback time
        self.last1d_sentiments= self.bars1d_sentiments[self.curr_time:self.curr_time+timedelta(wdw1d)].iloc[:1]
        # self.last1d = self.bars1d[self.curr_time-np.ceil(self.lkbk):self.curr_time].iloc[-self.lkbk:]
        # str_idx=random.randint((2*lkbk)+1, df.shape[0]-step_length_max-2)
        '''Making sure that window lengths are sufficient'''
        try:
            #assert(len(self.last5m)==self.lkbk)
            #assert(len(self.last1h)==self.lkbk)
            assert(len(self.last1d)==self.lkbk)
        except:
            print('****Window length too short****')
            #print(len(self.last5m),len(self.last1h),len(self.last1d))
            print(len(self.last1d))

            if self.run_mode == 'sequential':
                self.init_idx = self.curr_idx
                self.reset()
            else:
                self.reset()
        try:
            #assert(len(self.last5m)==self.lkbk)
            #assert(len(self.last1h)==self.lkbk)
            assert(len(self.last1d_predicted)==lkfw)
        except:
            print('****Forward Window length too short****')
            #print(len(self.last5m),len(self.last1h),len(self.last1d))
            print(len(self.last1d_predicted))

            if self.run_mode == 'sequential':
                self.init_idx = self.curr_idx
                self.reset()
            else:
                self.reset()

    def _get_reward(self):
        if self.position == 1 and self.is_over:
            # pnl = ((self.curr_price - self.entry)/self.entry)*self.numstock*100 #mj multiplied by num stock
            pnl = ((self.prev_price - self.entry)/self.entry)*self.numstock*100 #mj multiplied by num stock
            if pnl <0:
              pnl = 3*pnl
            #self.reward = np.sign(pnl)#-(self.curr_idx - self.start_idx)/1000.
            self.reward = pnl

        elif self.position == -1 and self.is_over:
            # pnl = ((-self.curr_price + self.entry)/self.entry)*self.numstock*100 #mj multiplied by num stock
            pnl = ((-self.prev_price + self.entry)/self.entry)*self.numstock*100 #mj multiplied by num stock
            if pnl <0:
              pnl = 3*pnl
            #self.reward = np.sign(pnl)#-(self.curr_idx - self.start_idx)/1000.
            self.reward = pnl

        # elif (self.position == -1 or self.position == 1) and (self.is_over == False):
        #     pnl = (self.curr_price - self.entry)/self.entry
        #     self.reward = pnl

        #print('entry:',self.entry,'exit:',self.curr_price,'pos:',self.position,'pnl:',pnl,self.reward)
        return self.reward

    def observe(self):
        return np.array([self.state])

    def act(self, action):

        self._update_state(action)
        reward = self.reward
        game_over = self.is_over
        return self.observe(), reward, game_over,self.position,self.prev_price,self.curr_idx,self.entry,self.trade_len,self.position_test

    def reset(self):

        self.pnl = 0
        self.entry = 0
        self._time_of_day = 0
        self._day_of_week = 0

        if self.run_mode == 'random':
            self.curr_idx = random.randint((2*lkbk)+1, int(self.df.shape[0]*3/4))#mj

        elif self.run_mode == 'sequential':
            self.curr_idx = self.init_idx

        # self.t_in_secs = (self.df.index[-1]-self.df.index[0]).total_seconds()
        self.start_idx = self.curr_idx
        self.curr_time = self.df.index[self.curr_idx]
        #self.curr_price=df.index[self.curr_idx]
        #self.bars1h = df['Close'].resample('1H',label='right',closed='right').ohlc().dropna()
        self.bars1d = self.df['Close'].resample('1D',label='right',closed='right').ohlc().dropna()#MJ
        self.bars1d_predicted = self.df['Prices_Predicted'].resample('1D',label='right',closed='right').ohlc().dropna()
        self.bars1d_sentiments = self.df['sentiments'].resample('1D',label='right',closed='right').ohlc().dropna()

        # self.bars1d_predicted = self.df['Prices_Predicted'].dropna()

        # self._get_last_N_timebars()
        self.state = []
        self.position = 0
        self._update_state(100)
        #return self.state

    def state_len(self):
      return len(self.state)