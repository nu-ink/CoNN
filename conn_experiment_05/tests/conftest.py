import pytest
import torch


@pytest.fixture(scope="session", autouse=True)
def single_thread_numerics():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)
