"""Main entry point for Spend It Right backend."""
import argparse
import logging
from datetime import datetime, timedelta

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.data.schema import Base
from src.data.ingest import DataIngestion
from src.agents.trend_scout import create_trend_scout_agent
from src.agents.influencer_intel import create_influencer_intel_agent
from src.agents.campaign_auditor import create_campaign_auditor_agent
from src.agents.planner import create_planner_agent
from src.agents.graph import run_plan_generation

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

import os
DB_PATH = os.environ.get("SPEND_IT_RIGHT_DB", "data/spend_it_right_youniverse.db")


def get_session():
    engine = create_engine(f"sqlite:///{DB_PATH}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    return Session()


def cmd_generate_data(args):
    """Generate synthetic training data."""
    logger.info("Generating synthetic data...")
    ingest = DataIngestion(db_path=DB_PATH, seed=args.seed)
    ingest.generate_synthetic_data(num_creators=args.creators, months=args.months)
    stats = ingest.get_stats()
    logger.info(f"Data generation complete: {stats}")


def cmd_train_intel(args):
    """Train the Influencer Intel model."""
    logger.info("Training Influencer Intel model...")
    session = get_session()

    intel = create_influencer_intel_agent(session)

    from src.data.schema import Creator
    unseen = session.query(Creator.id).filter(Creator.is_unseen == True).all()
    unseen_ids = [u.id for u in unseen]

    split_date = datetime.now() - timedelta(weeks=8)

    metrics = intel.train(split_date, unseen_ids)
    logger.info(f"Training metrics: {metrics}")


def cmd_evaluate(args):
    """Evaluate all agents on test dates."""
    logger.info("Running evaluation...")
    session = get_session()

    test_dates = [datetime.now() - timedelta(weeks=w) for w in range(8, 3, -1)]

    scout = create_trend_scout_agent(session)
    scout_results = scout.evaluate_on_test_dates(test_dates)
    logger.info(f"Trend Scout: {scout_results['avg_top10_in_top20pct']:.2f}/10 in top 20%")

    intel = create_influencer_intel_agent(session)
    brief_topics = ["skincare", "sunscreen", "beauty", "outdoor", "sunprotection", "spf"]
    intel_results = intel.run_on_test_dates(test_dates, brief_topics)
    logger.info(f"Influencer Intel: MAE={intel_results['overall_mae']:.4f}, Coverage={intel_results['overall_coverage']:.2%}")

    auditor = create_campaign_auditor_agent(session)
    auditor_results = auditor.evaluate_on_test_draws(n_draws=20, n_creators_per_draw=50)
    logger.info(
        f"Campaign Auditor: {auditor_results.get('avg_caught_total', 0):.2f}/10 caught "
        f"(baseline: {auditor_results.get('baseline_avg_caught_total', 0):.2f}/10, "
        f"by_type: {auditor_results.get('avg_caught_by_type', {})})"
    )

    from src.data.schema import ModelMetrics
    for model_name, results in [
        ("trend_scout", scout_results),
        ("influencer_intel", intel_results),
    ]:
        if "avg_top10_in_top20pct" in results:
            metric = ModelMetrics(
                model_name=model_name,
                metric_name="avg_top10_in_top20pct",
                value=results["avg_top10_in_top20pct"],
                dataset="test",
                split_date=test_dates[0],
            )
            session.add(metric)
        if "overall_mae" in results:
            for name, val in [("mae", results["overall_mae"]), ("coverage", results["overall_coverage"])]:
                metric = ModelMetrics(
                    model_name=model_name,
                    metric_name=name,
                    value=val,
                    dataset="test",
                    split_date=test_dates[0],
                )
                session.add(metric)

    session.commit()
    logger.info("Evaluation complete!")


def cmd_generate_plan(args):
    """Generate a spending plan for a brief."""
    logger.info(f"Generating plan for brief {args.brief_id}...")
    session = get_session()

    plan_date = args.date or datetime.now()
    result = run_plan_generation(
        brief_id=args.brief_id,
        plan_date=plan_date,
        budget=args.budget,
        session=session
    )

    if result["success"]:
        plan = result["plan"]
        logger.info(f"Plan generated successfully!")
        logger.info(f"  Allocated: {plan['total_allocated']:,} / {plan['budget']:,}")
        logger.info(f"  Creators: {len(plan['allocations'])}")
        for alloc in plan['allocations']:
            logger.info(f"  #{alloc['rank']} @{alloc['username']} ({alloc['category']}) - "
                        f"{alloc['num_posts']} posts, {alloc['amount']:,}, "
                        f"Expected: {alloc['expected_low']:,}-{alloc['expected_high']:,}")
    else:
        logger.error(f"Plan generation failed: {result['error']}")


def cmd_run_api(args):
    """Run the FastAPI server."""
    import uvicorn
    uvicorn.run(
        "src.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


def main():
    parser = argparse.ArgumentParser(description="Spend It Right - Multi-agent creator budget allocation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate-data", help="Generate synthetic training data")
    gen_parser.add_argument("--creators", type=int, default=400)
    gen_parser.add_argument("--months", type=int, default=18)
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.set_defaults(func=cmd_generate_data)

    train_parser = subparsers.add_parser("train-intel", help="Train Influencer Intel model")
    train_parser.set_defaults(func=cmd_train_intel)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate all agents on test dates")
    eval_parser.set_defaults(func=cmd_evaluate)

    plan_parser = subparsers.add_parser("generate-plan", help="Generate spending plan for a brief")
    plan_parser.add_argument("brief_id", type=int)
    plan_parser.add_argument("--date", type=lambda s: datetime.fromisoformat(s))
    plan_parser.add_argument("--budget", type=int)
    plan_parser.set_defaults(func=cmd_generate_plan)

    api_parser = subparsers.add_parser("run-api", help="Run FastAPI server")
    api_parser.add_argument("--host", default="0.0.0.0")
    api_parser.add_argument("--port", type=int, default=8000)
    api_parser.add_argument("--reload", action="store_true")
    api_parser.set_defaults(func=cmd_run_api)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()