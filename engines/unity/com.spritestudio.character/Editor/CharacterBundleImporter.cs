using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Animations;
using UnityEditor.U2D.Sprites;
using UnityEngine;

namespace SpriteStudio.Character.Editor
{
    /// <summary>Imports a sprite-studio-character/1 bundle into the project.
    ///
    /// Layout under the target folder (default Assets/SpriteStudio/&lt;character&gt;):
    /// Bundle/ (a copy of the bundle; pages become sliced sprite textures), Clips/&lt;Clip&gt;.anim,
    /// Data/&lt;Clip&gt;.asset (ClipData), &lt;character&gt;.asset (CharacterDefinition) and
    /// &lt;character&gt;.controller. Importing again updates every asset in place, so scenes and
    /// prefabs keep their references.</summary>
    public static class CharacterBundleImporter
    {
        public const string EventFunction = nameof(SpriteCharacterController.OnSpriteStudioEvent);
        internal static bool Importing;

        public static CharacterDefinition Import(string bundlePath, string targetFolder = null, bool allowDraft = false)
        {
            string indexPath = ResolveIndex(bundlePath);
            var index = BundleJson.Read<BundleIndex>(indexPath);
            if (index.Schema != "sprite-studio-character/1")
                throw new InvalidDataException($"{indexPath} is not a sprite-studio-character/1 bundle ({index.Schema}).");
            if (index.Gate?.Status != "validated" && !allowDraft)
                throw new InvalidOperationException($"Bundle {index.CharacterId} is a draft: {index.Gate?.Blocking.Count ?? 0} clips are not validated. Import with allowDraft to use it anyway.");
            targetFolder ??= $"Assets/SpriteStudio/{index.CharacterId}";
            Importing = true;
            try
            {
                EnsureFolder(targetFolder);
                string bundleFolder = CopyBundle(Path.GetDirectoryName(indexPath), $"{targetFolder}/Bundle");
                AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);
                var clips = new Dictionary<string, ClipData>();
                foreach (var reference in index.Clips)
                {
                    string clipPath = $"{bundleFolder}/{reference.Path}";
                    var document = BundleJson.Read<ClipDoc>(clipPath);
                    float ppu = document.PixelsPerUnit ?? index.Units.PixelsPerUnit ?? 100f;
                    var sprites = SliceSprites(Path.GetDirectoryName(clipPath).Replace('\\', '/'), document, ppu);
                    var animation = WriteAnimation($"{targetFolder}/Clips", document, sprites);
                    clips[document.Name] = WriteClipData($"{targetFolder}/Data", document, reference, animation, ppu);
                }
                var definition = WriteDefinition(targetFolder, index, clips, $"{bundleFolder}/{Path.GetFileName(indexPath)}");
                definition.controller = AnimatorControllerGenerator.Generate($"{targetFolder}/{index.CharacterId}.controller", index, clips);
                EditorUtility.SetDirty(definition);
                AssetDatabase.SaveAssets();
                return definition;
            }
            finally
            {
                Importing = false;
            }
        }

        static string ResolveIndex(string path)
        {
            if (File.Exists(path) && path.EndsWith(".sscharacter", StringComparison.OrdinalIgnoreCase)) return path;
            if (Directory.Exists(path))
            {
                var found = Directory.GetFiles(path, "*.sscharacter");
                if (found.Length == 1) return found[0];
            }
            throw new FileNotFoundException($"No single .sscharacter index at {path}.");
        }

        static void EnsureFolder(string folder)
        {
            folder = folder.Replace('\\', '/').TrimEnd('/');
            if (AssetDatabase.IsValidFolder(folder)) return;
            string parent = Path.GetDirectoryName(folder).Replace('\\', '/');
            EnsureFolder(parent);
            AssetDatabase.CreateFolder(parent, Path.GetFileName(folder));
        }

        /// <summary>Copy the bundle into the project unless it already lives at that folder.</summary>
        static string CopyBundle(string source, string target)
        {
            string from = Path.GetFullPath(source).TrimEnd(Path.DirectorySeparatorChar);
            string to = Path.GetFullPath(target).TrimEnd(Path.DirectorySeparatorChar);
            if (!string.Equals(from, to, StringComparison.OrdinalIgnoreCase))
            {
                foreach (var file in Directory.GetFiles(from, "*", SearchOption.AllDirectories))
                {
                    if (file.EndsWith(".meta")) continue;
                    string destination = Path.Combine(to, Path.GetRelativePath(from, file));
                    Directory.CreateDirectory(Path.GetDirectoryName(destination));
                    File.Copy(file, destination, true);
                }
            }
            return target.Replace('\\', '/');
        }

        static Dictionary<int, Sprite> SliceSprites(string clipFolder, ClipDoc document, float ppu)
        {
            var result = new Dictionary<int, Sprite>();
            for (int page = 0; page < document.Pages.Count; page++)
            {
                string pagePath = $"{clipFolder}/{document.Pages[page]}";
                var importer = (TextureImporter)AssetImporter.GetAtPath(pagePath);
                if (importer == null) throw new FileNotFoundException($"Page {pagePath} was not imported.");
                importer.textureType = TextureImporterType.Sprite;
                importer.spriteImportMode = SpriteImportMode.Multiple;
                importer.spritePixelsPerUnit = ppu;
                importer.filterMode = FilterMode.Point;
                importer.mipmapEnabled = false;
                importer.alphaIsTransparency = true;
                importer.textureCompression = TextureImporterCompression.Uncompressed;
                importer.npotScale = TextureImporterNPOTScale.None;
                importer.maxTextureSize = 16384;
                var size = PageSize(pagePath);
                var factory = new SpriteDataProviderFactories();
                factory.Init();
                var provider = factory.GetSpriteEditorDataProviderFromObject(importer);
                provider.InitSpriteEditorDataProvider();
                var existing = provider.GetSpriteRects().ToDictionary(r => r.name, r => r.spriteID);
                var rects = new List<SpriteRect>();
                foreach (var frame in document.Frames.Where(f => !f.Empty && f.Page == page))
                {
                    string name = SpriteName(document.Name, frame.Index);
                    rects.Add(new SpriteRect
                    {
                        name = name,
                        spriteID = existing.TryGetValue(name, out var id) ? id : GUID.Generate(),
                        rect = new Rect(frame.Rect.X, size.y - frame.Rect.Y - frame.Rect.Height, frame.Rect.Width, frame.Rect.Height),
                        alignment = SpriteAlignment.Custom,
                        pivot = new Vector2(frame.PivotNormUnity[0], frame.PivotNormUnity[1]),
                    });
                }
                provider.SetSpriteRects(rects.ToArray());
                var names = provider.GetDataProvider<ISpriteNameFileIdDataProvider>();
                names?.SetNameFileIdPairs(rects.Select(r => new SpriteNameFileIdPair(r.name, r.spriteID)));
                provider.Apply();
                importer.SaveAndReimport();
                var sprites = AssetDatabase.LoadAllAssetRepresentationsAtPath(pagePath).OfType<Sprite>().ToDictionary(s => s.name);
                foreach (var frame in document.Frames.Where(f => !f.Empty && f.Page == page))
                    if (sprites.TryGetValue(SpriteName(document.Name, frame.Index), out var sprite)) result[frame.Index] = sprite;
            }
            return result;
        }

        public static string SpriteName(string clip, int index) => $"{clip}_{index:D3}";

        static Vector2Int PageSize(string pagePath)
        {
            // PNG header: width and height are big-endian at bytes 16-23.
            var bytes = new byte[24];
            using (var stream = File.OpenRead(pagePath)) stream.Read(bytes, 0, 24);
            int Read(int offset) => bytes[offset] << 24 | bytes[offset + 1] << 16 | bytes[offset + 2] << 8 | bytes[offset + 3];
            return new Vector2Int(Read(16), Read(20));
        }

        static AnimationClip WriteAnimation(string folder, ClipDoc document, Dictionary<int, Sprite> sprites)
        {
            EnsureFolder(folder);
            string path = $"{folder}/{document.Name}.anim";
            var clip = AssetDatabase.LoadAssetAtPath<AnimationClip>(path);
            bool created = clip == null;
            if (created) clip = new AnimationClip { name = document.Name };
            clip.ClearCurves();
            clip.frameRate = document.Timebase.Fps;
            var binding = EditorCurveBinding.PPtrCurve("", typeof(SpriteRenderer), "m_Sprite");
            var keys = document.Frames.Select(f => new ObjectReferenceKeyframe
            {
                time = (float)f.TimeS,
                value = sprites.TryGetValue(f.Index, out var sprite) ? sprite : null,
            }).ToList();
            // Unity shows a sprite clip's last key for one frame period (clip length = last key + 1/frameRate).
            // A closing key one period before the end holds the last frame, so the clip lasts exactly as long as
            // the export; a last frame shorter than one period cannot be shortened and keeps one period.
            float closing = (float)(document.Timebase.DurationS - 1.0 / document.Timebase.Fps);
            if (closing > keys[^1].time + 1e-5f)
                keys.Add(new ObjectReferenceKeyframe { time = closing, value = keys[^1].value });
            AnimationUtility.SetObjectReferenceCurve(clip, binding, keys.ToArray());
            var settings = AnimationUtility.GetAnimationClipSettings(clip);
            settings.loopTime = document.Playback == "loop" || document.Kind == "hold";
            AnimationUtility.SetAnimationClipSettings(clip, settings);
            AnimationUtility.SetAnimationEvents(clip, document.Events.Select(e => new AnimationEvent
            {
                time = (float)e.TimeSeconds,
                functionName = EventFunction,
                stringParameter = e.Name,
                intParameter = (int)ParseAnatomy(e.Anatomy),
            }).ToArray());
            if (created) AssetDatabase.CreateAsset(clip, path);
            else EditorUtility.SetDirty(clip);
            return clip;
        }

        public static Anatomy ParseAnatomy(string anatomy) => anatomy switch
        {
            "left_foot" => Anatomy.LeftFoot,
            "right_foot" => Anatomy.RightFoot,
            "left_hand" => Anatomy.LeftHand,
            "right_hand" => Anatomy.RightHand,
            _ => Anatomy.None,
        };

        public static HubSide ParseSide(string side) => side switch { "left" => HubSide.Left, "right" => HubSide.Right, _ => HubSide.None };

        static InterruptPolicy ParsePolicy(string policy) => policy switch
        {
            "committed" => InterruptPolicy.Committed,
            "wait_for_window" => InterruptPolicy.WaitForWindow,
            "cancel_anywhere" => InterruptPolicy.CancelAnywhere,
            _ => InterruptPolicy.Unspecified,
        };

        static HubSide HubNameSide(string hub)
        {
            hub ??= "";
            if (hub.IndexOf("left", StringComparison.OrdinalIgnoreCase) >= 0) return HubSide.Left;
            if (hub.IndexOf("right", StringComparison.OrdinalIgnoreCase) >= 0) return HubSide.Right;
            return HubSide.None;
        }

        static ClipData WriteClipData(string folder, ClipDoc document, ClipRef reference, AnimationClip animation, float ppu)
        {
            EnsureFolder(folder);
            string path = $"{folder}/{document.Name}.asset";
            var data = AssetDatabase.LoadAssetAtPath<ClipData>(path);
            bool created = data == null;
            if (created) data = ScriptableObject.CreateInstance<ClipData>();
            data.name = document.Name;
            data.clipName = document.Name;
            data.state = document.State;
            data.transition = document.Transition;
            data.kind = document.Kind;
            data.side = ParseSide(document.Side);
            data.loop = document.Playback == "loop" || document.Kind == "hold";
            data.clip = animation;
            data.fps = document.Timebase.Fps;
            data.duration = (float)document.Timebase.DurationS;
            data.frameTimes = document.Frames.Select(f => (float)f.TimeS).ToArray();
            data.pixelsPerUnit = ppu;
            data.groundY = document.GroundYPx;
            data.events = document.Events.Select(e => new SpriteEventData
                { name = e.Name, frame = e.Frame, time = (float)e.TimeSeconds, anatomy = ParseAnatomy(e.Anatomy) }).ToList();
            data.windows = (document.Graph?.Windows ?? new List<WindowDoc>()).Select(w => new ExitWindow
                { frame = w.Frame, hub = w.Hub, side = HubNameSide(w.Hub) }).ToList();
            data.interrupts = (document.Graph?.Interrupts ?? new List<InterruptDoc>()).Select(i => new InterruptRange
                { start = i.Start, end = i.End, policy = ParsePolicy(i.Policy) }).ToList();
            data.entry = Handover(document.Handover?.Entry);
            data.exit = Handover(document.Handover?.Exit);
            data.drawnGroundSpeed = document.RootMotion?.DrawnGroundSpeedMps ?? 0f;
            int count = document.Frames.Count;
            var steps = Enumerable.Repeat(new Vector2(float.NaN, float.NaN), count).ToArray();
            foreach (var step in document.RootMotion?.Steps ?? new List<RootStepDoc>())
                if (step.Measured && step.To < count && step.ForwardPx.HasValue)
                    steps[step.To] = new Vector2(step.ForwardPx.Value / ppu, 0f);
            data.rootStepMetres = steps;
            // Image axes are x right, y down; forward follows the clip's drawn direction.
            float forward = document.Direction == "left" ? -1f : 1f;
            data.figureMetres = document.Frames.Select(f => f.Empty || f.TrimRect == null
                ? new Rect(float.NaN, float.NaN, float.NaN, float.NaN)
                : new Rect((f.TrimRect.X - f.PivotPx.X) / ppu, (document.GroundYPx - f.TrimRect.Y - f.TrimRect.Height) / ppu,
                           f.TrimRect.Width / ppu, f.TrimRect.Height / ppu)).ToArray();
            data.cameraMetres = Enumerable.Range(0, count).Select(i => document.CameraOffsetsPx != null && i < document.CameraOffsetsPx.Count
                ? new Vector2(forward * document.CameraOffsetsPx[i][0] / ppu, -document.CameraOffsetsPx[i][1] / ppu)
                : Vector2.zero).ToArray();
            data.validationStatus = document.Validation?.Override != null ? "overridden" : document.Validation?.Status;
            if (created) AssetDatabase.CreateAsset(data, path);
            else EditorUtility.SetDirty(data);
            return data;
        }

        static Handover Handover(HandoverDoc doc) => doc == null ? default : new Handover
        {
            present = true, clip = doc.Action, loopFrame = doc.Phase, loopFrameCount = doc.LoopFrameCount, hub = doc.Hub,
        };

        static CharacterDefinition WriteDefinition(string folder, BundleIndex index, Dictionary<string, ClipData> clips, string indexPath)
        {
            string path = $"{folder}/{index.CharacterId}.asset";
            var definition = AssetDatabase.LoadAssetAtPath<CharacterDefinition>(path);
            bool created = definition == null;
            if (created) definition = ScriptableObject.CreateInstance<CharacterDefinition>();
            definition.characterId = index.CharacterId;
            definition.templateId = index.Template.TemplateId;
            definition.templateHash = index.Template.Hash;
            definition.gateStatus = index.Gate?.Status;
            definition.pixelsPerUnit = index.Units.PixelsPerUnit ?? 100f;
            definition.fps = index.Fps;
            definition.authoredFacingRight = index.Facing?.Authored != "left";
            definition.mirror = index.Facing?.Mirror != "none";
            definition.swapAnatomy = index.Facing?.SwapAnatomy ?? true;
            definition.defaultState = index.Template.DefaultState;
            definition.sourceIndex = indexPath.Replace('\\', '/');
            definition.parameters = index.Template.Parameters.Select(p => new ParameterDefinition { name = p.Name, kind = ParameterKind(p.Type) }).ToList();
            definition.states = index.Template.States.Select(s => new StateDefinition
            {
                name = s.Name, kind = s.Kind, clips = s.Clips.ToArray(),
                speedRange = s.SpeedRange is { Count: 2 } ? new Vector2(s.SpeedRange[0], s.SpeedRange[1]) : Vector2.zero,
            }).ToList();
            definition.clips = clips.Values.ToList();
            if (created) AssetDatabase.CreateAsset(definition, path);
            else EditorUtility.SetDirty(definition);
            return definition;
        }

        public static ParameterKind ParameterKind(string type) => type switch
        {
            "int" => SpriteStudio.Character.ParameterKind.Int,
            "bool" => SpriteStudio.Character.ParameterKind.Bool,
            "trigger" => SpriteStudio.Character.ParameterKind.Trigger,
            _ => SpriteStudio.Character.ParameterKind.Float,
        };
    }
}
