import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from bson import ObjectId

from storage import (
    confirm_failure,
    hash_password,
    normalize_email,
    register_user,
    summarize_confirmed_failures,
    verify_password,
)


class StorageHelperTests(unittest.TestCase):
    def test_password_hash_is_salted_and_verified(self):
        first_hash = hash_password("secure-passphrase")
        second_hash = hash_password("secure-passphrase")

        self.assertNotEqual(first_hash, second_hash)
        self.assertTrue(verify_password("secure-passphrase", first_hash))
        self.assertFalse(verify_password("wrong-passphrase", first_hash))

    def test_email_is_normalized_and_rejects_missing_domain(self):
        self.assertEqual(normalize_email("  Driver@Example.com "), "driver@example.com")
        with self.assertRaises(ValueError):
            normalize_email("not-an-email")

    def test_registration_requires_car_name_and_model(self):
        users = Mock()
        database = SimpleNamespace(users=users)

        for car_name, car_model in (("", "Civic"), ("Daily car", "")):
            with self.subTest(car_name=car_name, car_model=car_model):
                with self.assertRaises(ValueError):
                    register_user(
                        database,
                        "driver@example.com",
                        "secure-passphrase",
                        car_name,
                        car_model,
                    )

        users.insert_one.assert_not_called()

    def test_confirmed_failure_summary_ignores_pending_reports(self):
        assessed_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        records = [
            {
                "assessed_at": assessed_at,
                "outcome": {
                    "status": "confirmed",
                    "failure_date": assessed_at + timedelta(days=4),
                    "component": "Engine",
                    "repair_cost": 100.0,
                },
            },
            {
                "assessed_at": assessed_at,
                "outcome": {
                    "status": "confirmed",
                    "failure_date": assessed_at + timedelta(days=8),
                    "component": "Engine",
                    "repair_cost": 200.0,
                },
            },
            {"outcome": {"status": "pending"}},
        ]

        self.assertEqual(
            summarize_confirmed_failures(records),
            {
                "confirmed_count": 2,
                "average_repair_cost": 150.0,
                "common_component": "Engine",
                "average_days_to_failure": 6.0,
            },
        )

    def test_failure_confirmation_is_scoped_and_time_limited(self):
        assessments = Mock()
        assessments.update_one.return_value = SimpleNamespace(modified_count=1)
        database = SimpleNamespace(assessments=assessments)
        user_id = ObjectId()
        assessment_id = ObjectId()
        failure_date = datetime.now(timezone.utc) - timedelta(days=1)

        updated = confirm_failure(
            database,
            user_id,
            str(assessment_id),
            failure_date,
            "Engine",
            125.0,
            "Overheating",
        )

        self.assertTrue(updated)
        query = assessments.update_one.call_args.args[0]
        self.assertEqual(query["user_id"], user_id)
        self.assertEqual(query["prediction"], 1)
        self.assertEqual(query["outcome.status"], "pending")
        self.assertIn("$gte", query["assessed_at"])
        self.assertIn("$lt", query["assessed_at"])
        self.assertIn("$gt", query["update_deadline"])


if __name__ == "__main__":
    unittest.main()
