"""离线资产与零遥测回归：本地 ONNX 权重可用，服务端不暴露任何上传/校准端点。"""

import importlib
import unittest

import numpy as np
import onnxruntime as ort

from zzz_auction.paths import resource_root


class OfflineAssetsTest(unittest.TestCase):
    def test_bundled_onnx_models_present(self):
        models = resource_root() / "data" / "models"
        for name in (
            "jev_student_int8.onnx",
            "zzz_yolo11n_v2_1.onnx",
            "zzz_ppg_policy_v5_best.onnx",
            "zzz_ppg_buy_v5_best.onnx",
            "zzz_ppg_auc_v5_best.onnx",
            "zzz_ppg_snipe_v5_best.onnx",
        ):
            path = models / name
            self.assertTrue(path.is_file(), f"缺少离线模型: {path}")
            self.assertGreater(path.stat().st_size, 1024, f"离线模型为空: {path}")

    def test_bundled_onnx_models_forward_contract(self):
        models = resource_root() / "data" / "models"
        contracts = {
            "jev_student_int8.onnx": (
                {
                    "state_vec": np.zeros((1, 1, 96), dtype=np.float32),
                    "query_vecs": np.zeros((1, 3, 16), dtype=np.float32),
                    "board_grid": np.zeros((1, 1, 10, 12), dtype=np.float32),
                },
                {
                    "noul_probs": (1, 3, 2),
                    "score_logits": (1, 10),
                    "choice_logits": (1, 10),
                },
            ),
            "zzz_ppg_policy_v5_best.onnx": (
                {
                    "obs": np.zeros((1, 33), dtype=np.float32),
                    "action_mask": np.ones((1, 5), dtype=bool),
                },
                {
                    "bid_logits": (1, 5),
                    "belief_pred": (1, 7),
                },
            ),
            "zzz_yolo11n_v2_1.onnx": (
                {
                    "images": np.zeros((1, 3, 640, 640), dtype=np.float32),
                },
                {
                    "output0": (1, 10, 8400),
                },
            ),
            "zzz_ppg_buy_v5_best.onnx": (
                {
                    "obs": np.zeros((1, 33), dtype=np.float32),
                    "card_feats": np.zeros((1, 12), dtype=np.float32),
                },
                {
                    "buy_logits": (1, 4),
                },
            ),
            "zzz_ppg_auc_v5_best.onnx": (
                {
                    "obs": np.zeros((1, 33), dtype=np.float32),
                    "cards_feats": np.zeros((1, 12), dtype=np.float32),
                    "auc_mask": np.ones((1, 4), dtype=bool),
                },
                {
                    "auc_logits": (1, 4),
                },
            ),
            "zzz_ppg_snipe_v5_best.onnx": (
                {
                    "obs": np.zeros((1, 33), dtype=np.float32),
                    "snipe_feats": np.zeros((1, 3), dtype=np.float32),
                },
                {
                    "snipe_logits": (1, 2),
                },
            ),
        }

        for name, (feed, expected_outputs) in contracts.items():
            sess = ort.InferenceSession(
                str(models / name),
                providers=["CPUExecutionProvider"],
            )
            input_names = [inp.name for inp in sess.get_inputs()]
            self.assertEqual(
                input_names,
                list(feed.keys()),
                f"{name} 输入节点名变化: {input_names}",
            )
            output_names = [out.name for out in sess.get_outputs()]
            self.assertEqual(
                output_names,
                list(expected_outputs.keys()),
                f"{name} 输出节点名变化: {output_names}",
            )
            results = sess.run(output_names, feed)
            for out_name, arr in zip(output_names, results, strict=True):
                self.assertEqual(
                    arr.shape,
                    expected_outputs[out_name],
                    f"{name} 输出 {out_name} 维度异常: {arr.shape}",
                )
                self.assertTrue(
                    np.isfinite(arr).all(),
                    f"{name} 输出 {out_name} 包含 NaN/Inf",
                )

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
