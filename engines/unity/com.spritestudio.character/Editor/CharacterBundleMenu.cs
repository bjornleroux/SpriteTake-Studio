using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace SpriteStudio.Character.Editor
{
    /// <summary>Menu items: import a bundle, and put an imported character into the open scene.</summary>
    public static class CharacterBundleMenu
    {
        [MenuItem("Tools/SpriteTake Studio/Import Character Bundle...")]
        public static void ImportBundle()
        {
            string path = EditorUtility.OpenFilePanel("Import SpriteTake Studio character bundle", "", "sscharacter");
            if (string.IsNullOrEmpty(path)) return;
            var index = BundleJson.Read<BundleIndex>(path);
            bool allowDraft = false;
            if (index.Gate?.Status != "validated")
            {
                allowDraft = EditorUtility.DisplayDialog("Draft bundle",
                    $"{index.CharacterId} is a draft: {index.Gate?.Blocking.Count ?? 0} clips are missing or not validated. Import it anyway?",
                    "Import draft", "Cancel");
                if (!allowDraft) return;
            }
            try
            {
                var definition = CharacterBundleImporter.Import(path, null, allowDraft);
                Selection.activeObject = definition;
                EditorGUIUtility.PingObject(definition);
            }
            catch (Exception exception)
            {
                EditorUtility.DisplayDialog("Import failed", exception.Message, "OK");
                Debug.LogException(exception);
            }
        }

        [MenuItem("Tools/SpriteTake Studio/Add Character To Scene", true)]
        static bool CanAddToScene() => Selection.activeObject is CharacterDefinition;

        [MenuItem("Tools/SpriteTake Studio/Add Character To Scene")]
        public static void AddToScene() => CreateCharacter((CharacterDefinition)Selection.activeObject);

        /// <summary>A GameObject with SpriteRenderer, Animator and SpriteCharacterController bound to the definition.</summary>
        public static GameObject CreateCharacter(CharacterDefinition definition)
        {
            var go = new GameObject(definition.characterId);
            var renderer = go.AddComponent<SpriteRenderer>();
            var animator = go.AddComponent<Animator>();
            animator.runtimeAnimatorController = definition.controller;
            var controller = go.AddComponent<SpriteCharacterController>();
            controller.definition = definition;
            var idle = definition.states.FirstOrDefault(s => s.name == definition.defaultState);
            var first = idle.clips != null && idle.clips.Length > 0 ? definition.Clip(idle.clips[0]) : null;
            if (first != null && first.clip != null)
            {
                var binding = EditorCurveBinding.PPtrCurve("", typeof(SpriteRenderer), "m_Sprite");
                var keys = AnimationUtility.GetObjectReferenceCurve(first.clip, binding);
                if (keys != null && keys.Length > 0) renderer.sprite = keys[0].value as Sprite;
            }
            Undo.RegisterCreatedObjectUndo(go, "Add SpriteTake Studio character");
            Selection.activeGameObject = go;
            return go;
        }
    }

    /// <summary>Re-imports a character when its .sscharacter changes inside the project
    /// (for example when a new bundle version is copied over the Bundle folder).</summary>
    class CharacterBundlePostprocessor : AssetPostprocessor
    {
        static void OnPostprocessAllAssets(string[] imported, string[] deleted, string[] moved, string[] movedFrom)
        {
            if (CharacterBundleImporter.Importing) return;
            foreach (string path in imported.Where(p => p.EndsWith(".sscharacter", StringComparison.OrdinalIgnoreCase)))
            {
                string full = Path.GetFullPath(path).Replace('\\', '/');
                foreach (string guid in AssetDatabase.FindAssets("t:CharacterDefinition"))
                {
                    var definition = AssetDatabase.LoadAssetAtPath<CharacterDefinition>(AssetDatabase.GUIDToAssetPath(guid));
                    if (definition == null || string.IsNullOrEmpty(definition.sourceIndex)) continue;
                    if (!string.Equals(Path.GetFullPath(definition.sourceIndex).Replace('\\', '/'), full, StringComparison.OrdinalIgnoreCase)) continue;
                    string folder = Path.GetDirectoryName(AssetDatabase.GetAssetPath(definition)).Replace('\\', '/');
                    bool draft = definition.gateStatus != "validated";
                    EditorApplication.delayCall += () => CharacterBundleImporter.Import(path, folder, draft);
                }
            }
        }
    }
}
