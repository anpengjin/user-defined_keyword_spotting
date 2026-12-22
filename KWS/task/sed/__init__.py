"""sed 任务包：玻璃破碎声（glass break）检测，传统信号处理 + 规则判决。

不依赖任何训练模型/神经网络：feature.py 出逐帧声学证据，detector.py 用因果
状态机做窗口统计与加权规则打分，synth.py 提供可复现的合成自检集。
"""
