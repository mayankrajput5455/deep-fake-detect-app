import timm

def get_model(name="efficientnet_b0", num_classes=2, pretrained=True):
    model = timm.create_model(name, pretrained=pretrained, num_classes=num_classes)
    return model
