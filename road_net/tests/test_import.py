def test_import():
    import road_net
    assert hasattr(road_net, "__version__")
