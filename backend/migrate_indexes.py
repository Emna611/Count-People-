"""
Migration des index MongoDB pour Vision DB
Usage:
  python migrate_indexes.py            # assure/tente de créer les index requis
  python migrate_indexes.py --drop     # supprime les index non désirés (prudence)
"""
from setup_database import DatabaseSetup
import sys

if __name__ == "__main__":
    drop = len(sys.argv) > 1 and sys.argv[1] in ("--drop", "--drop-extra")
    ds = DatabaseSetup()
    ds.rebuild_indexes(drop_extra=drop)
    ds.close()
    print("\n✅ Migration des index effectuée.")
