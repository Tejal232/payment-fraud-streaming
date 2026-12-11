"""fraudstream: real-time payment fraud anomaly detection platform.

Module map (see docs/architecture.md for contracts):
- stream:    record schemas and broker client (Redpanda/Kafka, Kinesis adapter)
- producer:  CSV/synthetic transaction emission onto the transactions topic
- features:  point-in-time online feature computation over keyed window state
- model:     detector implementations and the versioned model registry
- scorer:    streaming score consumer: model ensemble + rank fusion
- alerts:    alert-budget controller, deterministic rules, notifier
- backtest:  delayed-label simulation, prequential replay, evaluation metrics
- api:       FastAPI review/health endpoints
"""

__version__ = "0.1.0"
