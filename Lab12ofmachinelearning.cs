using Unity.InferenceEngine;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

public class LabTwelve : MonoBehaviour
{
    WebCamTexture webcam;
    Worker worker;
    string[] labels;
    string text = "Detecting...";
    Color color = Color.white;
    float latency, nextTime;
    const int Size = 224;
    static readonly float[] Mean = { 0.485f, 0.456f, 0.406f };
    static readonly float[] Std = { 0.229f, 0.224f, 0.225f };

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Launch() => new GameObject("LabTwelveRunner").AddComponent<LabTwelve>();

    void Start()
    {
#if UNITY_EDITOR
        var model = AssetDatabase.LoadAssetAtPath<ModelAsset>("Assets/mobilenetv2-7.onnx");
        var file = AssetDatabase.LoadAssetAtPath<TextAsset>("Assets/imagenet_classes.txt");
        labels = file.text.Trim().Split('\n');
        worker = new Worker(ModelLoader.Load(model), BackendType.GPUCompute);
#endif
        webcam = new WebCamTexture();
        webcam.Play();
    }

    void Update()
    {
        if (worker == null || !webcam.didUpdateThisFrame || webcam.width < 100) return;
        if (Time.time < nextTime) return;
        nextTime = Time.time + 0.5f;

        // centre square of the frame, resized to 224x224
        Color32[] px = webcam.GetPixels32();
        int w = webcam.width, h = webcam.height, side = Mathf.Min(w, h);
        int x0 = (w - side) / 2, y0 = (h - side) / 2;
        var data = new float[3 * Size * Size];
        for (int y = 0; y < Size; y++)
            for (int x = 0; x < Size; x++)
            {
                Color32 p = px[(y0 + side - 1 - y * side / Size) * w + x0 + x * side / Size];
                int i = y * Size + x;
                data[i] = (p.r / 255f - Mean[0]) / Std[0];
                data[Size * Size + i] = (p.g / 255f - Mean[1]) / Std[1];
                data[2 * Size * Size + i] = (p.b / 255f - Mean[2]) / Std[2];
            }

        float start = Time.realtimeSinceStartup;
        using var input = new Tensor<float>(new TensorShape(1, 3, Size, Size), data);
        worker.Schedule(input);
        using var output = (worker.PeekOutput() as Tensor<float>).ReadbackAndClone();
        float[] s = output.DownloadToArray();
        latency = (Time.realtimeSinceStartup - start) * 1000f;

        int best = 0;
        for (int i = 1; i < s.Length; i++)
            if (s[i] > s[best]) best = i;
        double sum = 0;
        foreach (float v in s) sum += System.Math.Exp(v - s[best]);
        float conf = (float)(1.0 / sum);

        text = $"{labels[best].Trim()}  {conf * 100f:0}%";
        color = conf > 0.6f ? Color.green : conf > 0.3f ? Color.yellow : Color.red;
    }

    void OnGUI()
    {
        if (webcam == null || webcam.width < 100) return;

        float scale = Mathf.Min((float)Screen.width / webcam.width, (float)Screen.height / webcam.height);
        float w = webcam.width * scale, h = webcam.height * scale;
        var view = new Rect((Screen.width - w) / 2, (Screen.height - h) / 2, w, h);
        GUI.DrawTexture(view, webcam);

        var style = new GUIStyle(GUI.skin.box) { fontSize = Mathf.Max(16, Screen.height / 22) };
        style.normal.textColor = color;
        GUI.Box(new Rect(view.center.x - w * 0.35f, view.y + h * 0.08f, w * 0.7f, style.fontSize * 1.8f), text, style);
        GUI.Box(new Rect(view.x + 10, view.yMax - style.fontSize * 2.2f, w * 0.4f, style.fontSize * 1.8f),
                $"Latency: {latency:0} ms", style);
    }

    void OnDestroy()
    {
        worker?.Dispose();
        if (webcam != null) webcam.Stop();
    }
}