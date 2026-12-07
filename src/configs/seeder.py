from src.configs.database import SessionLocal
from src.entities.CefrLevelEntity import CefrLevel

DEFAULT_CEFR_LEVELS = [
    {
        "code": "A1",
        "label": "Breakthrough / Beginner",
        "min_writing_score": 1.0,
        "min_speaking_score": 0.0,
    },
    {
        "code": "A2",
        "label": "Waystage / Elementary",
        "min_writing_score": 1.5,
        "min_speaking_score": 3.0,
    },
    {
        "code": "B1",
        "label": "Threshold / Intermediate",
        "min_writing_score": 2.2,
        "min_speaking_score": 4.5,
    },
    {
        "code": "B2",
        "label": "Vantage / Upper Intermediate",
        "min_writing_score": 3.0,
        "min_speaking_score": 6.0,
    },
    {
        "code": "C1",
        "label": "Effective Operational Proficiency",
        "min_writing_score": 3.8,
        "min_speaking_score": 7.5,
    },
    {
        "code": "C2",
        "label": "Proficient / Mastery",
        "min_writing_score": 4.5,
        "min_speaking_score": 8.5,
    },
]


def seed_cefr_levels() -> None:
    """Mengisi data master CEFR (A1-C2) jika belum ada di database."""
    db = SessionLocal()
    try:
        existing_codes = {row[0] for row in db.query(CefrLevel.code).all()}
        added_count = 0
        for item in DEFAULT_CEFR_LEVELS:
            if item["code"] not in existing_codes:
                db.add(CefrLevel(**item))
                added_count += 1

        if added_count > 0:
            db.commit()
            print(
                f"[Seeder] Berhasil mengisi {added_count} data master mtr_cefr_levels."
            )
        else:
            print("[Seeder] Data master mtr_cefr_levels sudah lengkap.")
    except Exception as exc:
        db.rollback()
        print(f"[Seeder] Peringatan gagal seed mtr_cefr_levels: {exc}")
    finally:
        db.close()
