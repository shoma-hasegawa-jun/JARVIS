"""Capture authorization and cleanup tests without touching an audio device."""
import pytest

from jarvis.policy.broker import ActionProposal, ActionRule, OwnerApprovalChannel, PolicyBroker, PolicyDenied, RiskTier
from jarvis.voice.desktop import Recorder


def test_default_policy_refuses_microphone():
    p = PolicyBroker()
    with pytest.raises(PolicyDenied):
        OwnerApprovalChannel(p).approve(ActionProposal("voice.microphone", "push-to-talk", {"max_seconds": 30}))


def test_capture_is_bounded_and_approval_cannot_be_reused():
    p = PolicyBroker()
    p.rules["voice.microphone"] = ActionRule(RiskTier.R2_EXTERNAL, True)
    proposal = ActionProposal("voice.microphone", "push-to-talk", {"max_seconds": 30})
    approval = OwnerApprovalChannel(p).approve(proposal)
    commands = []
    r = Recorder(p, commands.append)
    r.start(proposal, approval)
    assert commands[-1] == "record jarvis_capture to 30000"
    r.close()
    assert commands[-1] == "close jarvis_capture"
    with pytest.raises(PolicyDenied):
        r.start(proposal, approval)


def test_device_is_closed_on_configuration_error():
    p = PolicyBroker()
    p.rules["voice.microphone"] = ActionRule(RiskTier.R2_EXTERNAL, True)
    proposal = ActionProposal("voice.microphone", "push-to-talk", {"max_seconds": 30})
    commands = []

    def command(value):
        commands.append(value)
        if value.startswith("set "):
            raise RuntimeError("unsupported format")
    r = Recorder(p, command)
    with pytest.raises(RuntimeError):
        r.start(proposal, OwnerApprovalChannel(p).approve(proposal))
    assert commands[-1] == "close jarvis_capture"
    assert not r.active
