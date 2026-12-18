import unittest
from unittest.mock import Mock

from beamline_core.workbench_engine import _RayBackgroundProtocolClient, RayUIError


class RayBraggSettings(unittest.TestCase):
    def test_on_blaze_switch_and_readback(self):
        client = Mock()
        client.numeric_parameter_io = dict(reads=0, writes=0)
        client.getparam_float.side_effect = [4, 1.66, 2.834]
        setter = _RayBackgroundProtocolClient.setparam_numeric_if_needed
        self.assertTrue(setter(client, 'PG', 'cFactor', 2.834))
        self.assertEqual([call.args for call in client.setparam.call_args_list],
                         [('PG', 'elementMovement', 3), ('PG', 'cFactor', 2.834)])
        client.getparam_float.side_effect = [3, 1.66, 1.66]
        with self.assertRaisesRegex(RayUIError, 'RayUI returned c'):
            setter(client, 'PG', 'cFactor', 2.834)
