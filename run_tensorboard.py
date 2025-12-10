import tensorboard
from tensorboard.program import TensorBoard

logdir = "ppo_jsbgym_tensorboard"  # or your custom log directory

tb = TensorBoard()
tb.configure(argv=[None, '--logdir', logdir, '--port', '6006'])
url = tb.launch()

print("TensorBoard running at:", url)
