"""
@author: Viet Nguyen <nhviet1009@gmail.com>
"""

import gym_super_mario_bros # Super Mario environment
from gym.spaces import Box  # Defines observation space
from gym import Wrapper # Base class for wrapping/augmenting env
from nes_py.wrappers import JoypadSpace # Restricts action controls
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT, COMPLEX_MOVEMENT, RIGHT_ONLY
import cv2
import numpy as np
import subprocess as sp


class Monitor:
    def __init__(self, width, height, saved_path):
        # FFmpeg command to store game frames into a video file
        self.command = ["ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", "{}X{}".format(width, height),
                        "-pix_fmt", "rgb24", "-r", "80", "-i", "-", "-an", "-vcodec", "mpeg4", saved_path]
        try:
            # Open pipeline and write frames during gameplay
            self.pipe = sp.Popen(self.command, stdin=sp.PIPE, stderr=sp.PIPE)
        except FileNotFoundError:
            pass

    def record(self, image_array):
        # Push raw image data into video stream
        self.pipe.stdin.write(image_array.tostring())


def process_frame(frame):
    # Convert gameplay frame to grayscale, shrink, normalize
    if frame is not None:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (84, 84))[None, :, :] / 255.
        return frame
    else:
        return np.zeros((1, 84, 84))    # Black frame if None


class CustomReward(Wrapper):
    # Applies reward shaping and optional video monitoring
    def __init__(self, env=None, monitor=None):
        super(CustomReward, self).__init__(env)
        self.observation_space = Box(low=0, high=255, shape=(1, 84, 84))
        self.curr_score = 0
        if monitor:
            self.monitor = monitor
        else:
            self.monitor = None

    def step(self, action):
        state, reward, done, info = self.env.step(action)
        
        # Record frame if enabled
        if self.monitor:
            self.monitor.record(state)
            
        # Convert frame for RL agent
        state = process_frame(state)
        
        # Reward shaping: score improvement gives increments
        reward += (info["score"] - self.curr_score) / 40.
        self.curr_score = info["score"]
        
        # Big rewards/punishments for finishing or dying
        if done:
            if info["flag_get"]:
                reward += 50
            else:
                reward -= 50
        return state, reward / 10., done, info  # Normalize reward

    def reset(self):
        # Reset score and return initial processed frame
        self.curr_score = 0
        return process_frame(self.env.reset())


class CustomSkipFrame(Wrapper):
    # Runs same action across multiple frames for efficiency
    def __init__(self, env, skip=4):
        super(CustomSkipFrame, self).__init__(env)
        self.observation_space = Box(low=0, high=255, shape=(4, 84, 84))
        self.skip = skip

    def step(self, action):
        total_reward = 0
        states = []
        
        # Execute first step
        state, reward, done, info = self.env.step(action)
        
        # Repeat action for set number of frames
        for i in range(self.skip):
            if not done:
                state, reward, done, info = self.env.step(action)
                total_reward += reward
                states.append(state)
            else:
                states.append(state)
                
        # Stack frames for CNN input
        states = np.concatenate(states, 0)[None, :, :, :]
        return states.astype(np.float32), reward, done, info

    def reset(self):
        # Initialize with repeated first frame
        state = self.env.reset()
        states = np.concatenate([state for _ in range(self.skip)], 0)[None, :, :, :]
        return states.astype(np.float32)


def create_train_env(world, stage, action_type, output_path=None):
    # Create base Mario environment with selected level
    env = gym_super_mario_bros.make("SuperMarioBros-{}-{}-v0".format(world, stage))
    if output_path:
        monitor = Monitor(256, 240, output_path)
    else:
        monitor = None
        
    # Choose an action set
    if action_type == "right":
        actions = RIGHT_ONLY
    elif action_type == "simple":
        actions = SIMPLE_MOVEMENT
    else:
        actions = COMPLEX_MOVEMENT
    env = JoypadSpace(env, actions) # Restrict button inputs
    env = CustomReward(env, monitor)    # Apply reward shaping
    env = CustomSkipFrame(env)  # Enable action skipping
    
    # Return environment, observation input size, number of actions
    return env, env.observation_space.shape[0], len(actions)
