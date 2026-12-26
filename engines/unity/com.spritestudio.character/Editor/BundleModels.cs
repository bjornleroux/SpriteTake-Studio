using System.Collections.Generic;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Serialization;

namespace SpriteStudio.Character.Editor
{
    // JSON shapes of sprite-studio-character/1 and sprite-studio-clip/1 (docs/schemas in SpriteTake Studio).
    // Fields are PascalCase here and snake_case on disk.

    public class BundleIndex
    {
        public string Schema;
        public string CharacterId;
        public ProfileRef Profile;
        public Units Units;
        public float Fps;
        public Facing Facing;
        public TemplateDoc Template;
        public List<ClipRef> Clips = new();
        public Gate Gate;
    }

    public class ProfileRef { public string Id; public int Revision; }

    public class Units { public float StandingHeightPx; public float? PhysicalHeightM; public float? PixelsPerUnit; public string Unit; }

    public class Facing { public string Authored; public string Mirror; public bool SwapAnatomy; }

    public class Gate { public string Status; public List<Dictionary<string, object>> Blocking = new(); }

    public class TemplateDoc
    {
        public string TemplateId;
        public string Hash;
        public string DefaultState;
        public List<ParameterDoc> Parameters = new();
        public List<StateDoc> States = new();
        public List<TransitionDoc> Transitions = new();
    }

    public class ParameterDoc { public string Name; public string Type; }

    public class StateDoc
    {
        public string Name;
        public string Kind;
        public List<string> Clips = new();
        public string Interrupt;
        public List<float> SpeedRange;
        public VariantsDoc Variants;
    }

    public class VariantsDoc { public string Parameter; public List<TierDoc> Tiers = new(); }

    public class TierDoc { public string Clip; public float Target; public float Max; }

    public class TransitionDoc
    {
        public string From;
        public string To;
        public string Kind;
        public string Interrupt;
        public List<ConditionDoc> Conditions = new();
        public List<string> Clips = new();
    }

    public class ConditionDoc { public string Parameter; public string Op; public object Value; }

    public class ClipRef
    {
        public string Name;
        public string State;
        public string Transition;
        public string Kind;
        public string Side;
        public string Path;
        public string Sha256;
    }

    public class ClipDoc
    {
        public string Schema;
        public string Name;
        public string State;
        public string Transition;
        public string Kind;
        public string Side;
        public string Playback;
        public Timebase Timebase;
        public float? PixelsPerUnit;
        public List<FrameDoc> Frames = new();
        public List<string> Pages = new();
        public float GroundYPx;
        public string Direction;
        public bool Mirrorable;
        public RootMotionDoc RootMotion;
        public List<List<float>> CameraOffsetsPx = new();
        public List<EventDoc> Events = new();
        public GraphDoc Graph;
        public HandoverPair Handover;
        public ValidationDoc Validation;
    }

    public class Timebase { public float Fps; public int FrameCount; public double DurationS; public int Ticks; }

    public class RectDoc { public float X; public float Y; public float Width; public float Height; }

    public class PointDoc { public float X; public float Y; }

    public class FrameDoc
    {
        public int Index;
        public double TimeS;
        public double DurationS;
        public int Ticks;
        public bool Empty;
        public int? Page;
        public RectDoc Rect;
        public RectDoc TrimRect;
        public PointDoc PivotPx;
        public List<float> PivotNormUnity;
    }

    public class RootMotionDoc
    {
        public string Policy;
        public float? DrawnGroundSpeedMps;
        public List<RootStepDoc> Steps = new();
    }

    public class RootStepDoc { public int From; public int To; public float? DxPx; public float? ForwardPx; public bool Measured; }

    public class EventDoc { public string Name; public int Frame; public double TimeSeconds; public string Anatomy; public string Source; }

    public class GraphDoc
    {
        public string EntryHub;
        public string ExitHub;
        public List<WindowDoc> Windows = new();
        public List<InterruptDoc> Interrupts = new();
    }

    public class WindowDoc { public int Frame; public string Hub; }

    public class InterruptDoc { public int Start; public int End; public string Policy; }

    public class HandoverPair { public HandoverDoc Entry; public HandoverDoc Exit; }

    public class HandoverDoc { public string Action; public int Frame; public int Phase; public string Hub; public int LoopFrameCount; }

    public class ValidationDoc { public string Status; public string Override; }

    public static class BundleJson
    {
        static readonly JsonSerializerSettings Settings = new()
        {
            ContractResolver = new DefaultContractResolver { NamingStrategy = new SnakeCaseNamingStrategy() },
            MissingMemberHandling = MissingMemberHandling.Ignore,
            NullValueHandling = NullValueHandling.Ignore,
        };

        public static T Read<T>(string path) => JsonConvert.DeserializeObject<T>(File.ReadAllText(path), Settings);
    }
}
