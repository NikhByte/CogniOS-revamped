import os
import tempfile
import unittest
from logging.handlers import RotatingFileHandler
from unittest.mock import patch

import logging_utils


class LoggingUtilsTests(unittest.TestCase):
    def test_01_logs_rotate_and_respect_the_log_dir_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"COGNIOS_LOG_DIR": tmp}):
            logger = logging_utils.get_layer_logger("rotation_test")
            self.addCleanup(lambda: [h.close() or logger.removeHandler(h) for h in list(logger.handlers)])
            handler = logger.handlers[0]
            self.assertIsInstance(handler, RotatingFileHandler)
            self.assertEqual(handler.maxBytes, logging_utils.LOG_MAX_BYTES)
            self.assertGreater(handler.backupCount, 0)
            self.assertEqual(os.path.dirname(handler.baseFilename), os.path.realpath(tmp))

    def test_02_default_log_dir_is_next_to_the_code_not_the_current_folder(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COGNIOS_LOG_DIR", None)
            expected = os.path.join(os.path.dirname(os.path.abspath(logging_utils.__file__)), "logs")
            self.assertEqual(str(logging_utils.log_dir()), expected)

    def test_03_per_second_success_messages_are_debug_only(self):
        with open(os.path.join(os.path.dirname(os.path.abspath(logging_utils.__file__)), "cognios_as_daemon.py")) as fh:
            src = fh.read()
        self.assertNotIn('logger.info(f"Successfully saved metrics', src)
        self.assertNotIn("logger.info(\n                    f\"Snapshot committed", src)


if __name__ == "__main__":
    unittest.main()
