"""Play a trained 29-action G1 velocity policy on the authored terrain."""
import os
from pathlib import Path
import gobot
from gobot.rl.locomotion.heading_hold import HeadingHoldCfg
from gobot.rl.locomotion.presets import Experiment, task_config
from gobot.rl.locomotion.playback import VelocityPolicyPlayback

class Script(gobot.NodeScript):
    def _ready(self):
        self.playback = None
        self.running = False
        project = Path(self.context.project_path)
        value = os.environ.get('GOBOT_G1_POLICY', 'res://policies/g1_velocity.onnx')
        policy = project / value.removeprefix('res://') if value.startswith('res://') else Path(value).expanduser()
        if not policy.is_file():
            raise FileNotFoundError(
                f"G1 velocity policy is missing: {policy}. "
                "Restore the bundled policy from the checkout or reinstall Gobot. "
                "Export a trained g1-velocity checkpoint with "
                "python -m gobot.rl.locomotion.eval.verify_export "
                "--checkpoint <checkpoint.pt> --output <policy.onnx>, "
                "then set GOBOT_G1_POLICY to that ONNX path before starting the editor."
            )
        cfg = task_config(Experiment(robot="g1", recipe="baseline", stage="rough"), play=True)
        cfg.project_path = project
        hh_env = os.environ.get('GOBOT_HEADING_HOLD', '').strip().lower()
        heading_hold = HeadingHoldCfg(enabled=hh_env in {'1', 'true', 'yes', 'on'})
        self.playback = VelocityPolicyPlayback(
            self.context, self.get_root(), cfg, policy, heading_hold=heading_hold
        )
    def _physics_process(self, delta):
        inputs = getattr(self.context, 'input', None)
        if inputs is None:
            self.playback.command = (0., 0., 0.)
            return
        if inputs.is_key_pressed('R'):
            self.playback.session.reset()
        if inputs.is_key_pressed('T'):
            self.running = not self.running
        if inputs.is_key_pressed('H'):
            self.playback.set_heading_hold(not self.playback.heading_hold_enabled)
        if inputs.has_control_focus:
            self.playback.command = ((2. if self.running else 1.) * float(inputs.is_key_held('W')) - .3 * float(inputs.is_key_held('S')),
                .3 * (float(inputs.is_key_held('Q')) - float(inputs.is_key_held('E'))),
                .6 * (float(inputs.is_key_held('A')) - float(inputs.is_key_held('D'))))
        else:
            self.playback.command = (0., 0., 0.)
    def _exit_tree(self):
        if self.playback is not None:
            self.playback.close()
            self.playback = None
