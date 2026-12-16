"""离线资产与零遥测回归：本地 ONNX 权重可用，服务端不暴露任何上传/校准端点。"""

import importlib
import unittest

from zzz_auction.paths import resource_root


class OfflineAssetsTest(unittest.TestCase):
    def test_bundled_onnx_models_present(self):
        models = resource_root() / "data" / "models"
        for name in (
            "jev_student_int8.onnx",
            "zzz_yolo11n_v2_1.onnx",
            "zzz_ppg_policy_v4_best.onnx",
        ):
            path = models / name
            self.assertTrue(path.is_file(), f"缺少离线模型: {path}")
            self.assertGreater(path.stat().st_size, 1024, f"离线模型为空: {path}")

    def test_telemetry_and_calibration_modules_removed(self):
        for name in ("zzz_auction.telemetry", "zzz_auction.calibration"):
            with self.assertRaises(ImportError, msg=f"{name} 应已删除"):
                importlib.import_module(name)

    def test_server_exposes_no_upload_or_calibration_routes(self):
        from zzz_auction.server import app

        leaked = [
            route.path
            for route in app.routes
            if "telemetry" in route.path or "calibration" in route.path
        ]
        self.assertEqual(leaked, [])


if __name__ == "__main__":
    unittest.main()
