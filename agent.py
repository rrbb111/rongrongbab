"""主Agent启动入口；实现代码位于“智能体/调用”目录。"""

from 智能体.调用.主智能体 import TechnicianAgent, create_agent, main

__all__ = ["TechnicianAgent", "create_agent"]


if __name__ == "__main__":
    main()
