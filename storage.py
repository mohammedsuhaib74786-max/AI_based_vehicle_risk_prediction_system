import hashlib
import hmac
import math
import secrets
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from bson import ObjectId
from pymongo import MongoClient
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError


PASSWORD_ITERATIONS = 600_000
ASSESSMENT_WINDOW = timedelta(days=30)


class UserAlreadyExistsError(ValueError):
    pass


def connect_to_mongodb(uri: str, database_name: str) -> Database:
    client = MongoClient(uri, serverSelectionTimeoutMS=5000, tz_aware=True)
    client.admin.command("ping")
    database = client[database_name]
    database.users.create_index("email", unique=True)
    database.assessments.create_index([("user_id", 1), ("assessed_at", -1)])
    return database


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, PASSWORD_ITERATIONS
    )
    return f"pbkdf2_sha256${PASSWORD_ITERATIONS}${salt.hex()}${digest.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    try:
        algorithm, iterations, salt_hex, digest_hex = password_hash.split("$")
        if algorithm != "pbkdf2_sha256":
            return False
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


def normalize_email(email: str) -> str:
    normalized = email.strip().lower()
    if "@" not in normalized or normalized.startswith("@") or normalized.endswith("@"):
        raise ValueError("Enter a valid email address.")
    return normalized


def register_user(
    database: Database,
    email: str,
    password: str,
    car_name: str,
    car_model: str,
) -> ObjectId:
    normalized_email = normalize_email(email)
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    if not car_name.strip() or not car_model.strip():
        raise ValueError("Car name and model are required.")

    vehicle = {
        "_id": ObjectId(),
        "name": car_name.strip(),
        "model": car_model.strip(),
        "registered_at": datetime.now(timezone.utc),
    }
    try:
        result = database.users.insert_one({
            "email": normalized_email,
            "password_hash": hash_password(password),
            "created_at": datetime.now(timezone.utc),
            "vehicles": [vehicle],
        })
    except DuplicateKeyError as exc:
        raise UserAlreadyExistsError("An account already exists for that email.") from exc
    return result.inserted_id


def authenticate_user(database: Database, email: str, password: str) -> dict[str, Any] | None:
    try:
        normalized_email = normalize_email(email)
    except ValueError:
        return None
    user = database.users.find_one({"email": normalized_email})
    if user is None or not verify_password(password, user.get("password_hash", "")):
        return None
    return user


def add_vehicle(
    database: Database, user_id: ObjectId, car_name: str, car_model: str
) -> ObjectId:
    if not car_name.strip() or not car_model.strip():
        raise ValueError("Car name and model are required.")
    vehicle = {
        "_id": ObjectId(),
        "name": car_name.strip(),
        "model": car_model.strip(),
        "registered_at": datetime.now(timezone.utc),
    }
    result = database.users.update_one(
        {"_id": user_id}, {"$push": {"vehicles": vehicle}}
    )
    if result.matched_count != 1:
        raise ValueError("The signed-in account could not be found.")
    return vehicle["_id"]


def save_assessment(
    database: Database,
    user_id: ObjectId,
    vehicle: dict[str, Any],
    assessment: dict[str, Any],
) -> ObjectId:
    now = datetime.now(timezone.utc)
    result = database.assessments.insert_one({
        "user_id": user_id,
        "vehicle_id": vehicle["_id"],
        "vehicle_name": vehicle["name"],
        "vehicle_model": vehicle["model"],
        "assessed_at": now,
        "update_deadline": now + ASSESSMENT_WINDOW,
        "prediction": int(assessment["prediction"]),
        "risk_percentage": float(assessment["risk_percentage"]),
        "risk_level": assessment["risk_level"],
        "vehicle_inputs": assessment["vehicle_inputs"],
        "outcome": {"status": "pending"},
    })
    return result.inserted_id


def get_assessments(
    database: Database, user_id: ObjectId, limit: int = 50
) -> list[dict[str, Any]]:
    return list(
        database.assessments.find({"user_id": user_id})
        .sort("assessed_at", -1)
        .limit(limit)
    )


def get_open_assessments(
    database: Database, user_id: ObjectId
) -> list[dict[str, Any]]:
    now = datetime.now(timezone.utc)
    return list(
        database.assessments.find({
            "user_id": user_id,
            "prediction": 1,
            "outcome.status": "pending",
            "assessed_at": {"$gte": now - ASSESSMENT_WINDOW},
            "update_deadline": {"$gt": now},
        }).sort("assessed_at", -1)
    )


def get_confirmed_failures(
    database: Database, user_id: ObjectId
) -> list[dict[str, Any]]:
    return list(
        database.assessments.find(
            {"user_id": user_id, "outcome.status": "confirmed"},
            {"assessed_at": 1, "outcome": 1},
        )
    )


def confirm_failure(
    database: Database,
    user_id: ObjectId,
    assessment_id: str,
    failure_date: datetime,
    component: str,
    repair_cost: float | None,
    notes: str,
) -> bool:
    if not ObjectId.is_valid(assessment_id):
        return False
    if not component.strip():
        raise ValueError("Select or enter the failed component.")
    if repair_cost is not None and (
        not math.isfinite(repair_cost) or repair_cost < 0
    ):
        raise ValueError("Repair cost must be a non-negative number.")
    now = datetime.now(timezone.utc)
    if failure_date.tzinfo is None:
        failure_date = failure_date.replace(tzinfo=timezone.utc)
    if failure_date > now:
        raise ValueError("Failure date cannot be in the future.")
    result = database.assessments.update_one(
        {
            "_id": ObjectId(assessment_id),
            "user_id": user_id,
            "prediction": 1,
            "outcome.status": "pending",
            "assessed_at": {
                "$gte": now - ASSESSMENT_WINDOW,
                "$lt": failure_date + timedelta(days=1),
            },
            "update_deadline": {"$gt": now},
        },
        {
            "$set": {
                "outcome": {
                    "status": "confirmed",
                    "failure_date": failure_date,
                    "component": component.strip(),
                    "repair_cost": repair_cost,
                    "notes": notes.strip(),
                    "confirmed_at": now,
                }
            }
        },
    )
    return result.modified_count == 1


def summarize_confirmed_failures(records: list[dict[str, Any]]) -> dict[str, Any]:
    confirmed = [
        record for record in records
        if record.get("outcome", {}).get("status") == "confirmed"
    ]
    costs = [
        record["outcome"]["repair_cost"]
        for record in confirmed
        if record["outcome"].get("repair_cost") is not None
    ]
    components = Counter(
        record["outcome"]["component"]
        for record in confirmed
        if record["outcome"].get("component")
    )
    days_to_failure = [
        (
            record["outcome"]["failure_date"].date()
            - record["assessed_at"].date()
        ).days
        for record in confirmed
        if record["outcome"].get("failure_date") and record.get("assessed_at")
    ]
    return {
        "confirmed_count": len(confirmed),
        "average_repair_cost": sum(costs) / len(costs) if costs else None,
        "common_component": components.most_common(1)[0][0] if components else None,
        "average_days_to_failure": (
            sum(days_to_failure) / len(days_to_failure) if days_to_failure else None
        ),
    }
