from setting.use.CNN_use import CNN_use
from setting.use.frame_use import FrameUse


def main():
    cnn_use = CNN_use()
    frame_use = FrameUse()

    # Save the current model weights, then load them back before inference.
    cnn_use.save()
    print("model saved: model/cnn.pth")
    cnn_use.load()
    print("model loaded: model/cnn.pth")

    frame = frame_use.tensor("test", 0)
    logits, prediction = cnn_use.test(frame)
    prediction = prediction.item()

    print(f"input tensor shape: {tuple(frame.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"test ID 0 prediction: {prediction}")


if __name__ == "__main__":
    main()
