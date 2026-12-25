#include "manual_bindings_internal.hpp"

namespace gobot::python {

void RegisterManualNodeBindings(PyNodeClass& node_class, PyNode3DClass& node3d_class) {
    node_class
            .def_property_readonly("id", &NodeGetId)
            .def_property("name", &NodeGetName, &NodeSetName)
            .def_property("semantic_label",
                          [](const PyNodeHandle& handle) {
                              return handle.Resolve()->GetSemanticLabel();
                          },
                          [](PyNodeHandle& handle, const std::string& label) {
                              ExecuteSetNodeProperty(handle.Resolve(), "semantic_label", Variant(label));
                          })
            .def_property("stable_id",
                          [](const PyNodeHandle& handle) {
                              return handle.Resolve()->GetStableId();
                          },
                          [](PyNodeHandle& handle, const std::string& stable_id) {
                              if (!Node::IsValidStableId(stable_id)) {
                                  throw std::invalid_argument("invalid Node stable_id: '" + stable_id + "'");
                              }
                              ExecuteSetNodeProperty(handle.Resolve(), "stable_id", Variant(stable_id));
                          })
            .def_property_readonly("type", &NodeTypeName)
            .def_property_readonly("type_name", &NodeTypeName)
            .def_property_readonly("path", &NodeGetPath)
            .def_property_readonly("valid", &NodeIsValid)
            .def_property_readonly("is_scene_instance", &NodeIsSceneInstance)
            .def_property_readonly("scene_instance_path", &NodeGetSceneInstancePath)
            .def_property_readonly("is_inherited", &NodeIsInherited)
            .def_property_readonly("is_local_child", &NodeIsLocalChild)
            .def_property_readonly("unresolved_attachments", &NodeGetUnresolvedAttachments)
            .def_property_readonly("child_count", [](const PyNodeHandle& handle) {
                return handle.Resolve()->GetChildCount();
            })
            .def_property_readonly("children", &GetNodeChildren)
            .def_property_readonly("parent", &NodeGetParent)
            .def_property_readonly("groups", &NodeGetGroups)
            .def_property_readonly("persistent_groups", &NodeGetPersistentGroups)
            .def("add_to_group",
                 &NodeAddToGroup,
                 py::arg("group"),
                 py::arg("persistent") = false)
            .def("remove_from_group", &NodeRemoveFromGroup, py::arg("group"))
            .def("is_in_group", &NodeIsInGroup, py::arg("group"))
            .def("find_nodes_in_group", &NodeFindNodesInGroup, py::arg("group"))
            .def("find_nodes_by_type",
                 &NodeFindNodesByType,
                 py::arg("type_name"),
                 py::arg("include_derived") = true)
            .def("child", &GetNodeChild, py::arg("index"))
            .def("find", &FindNode, py::arg("path"))
            .def("add_child", &NodeAddChild, py::arg("child"), py::arg("force_readable_name") = false)
            .def("add_scene_instance",
                 &NodeAddSceneInstance,
                 py::arg("scene_path"),
                 py::arg("force_readable_name") = true)
            .def("delete_unresolved_attachment",
                 &NodeDeleteUnresolvedAttachment,
                 py::arg("attachment_id"))
            .def("reattach_unresolved_attachment",
                 &NodeReattachUnresolvedAttachment,
                 py::arg("attachment_id"),
                 py::arg("parent_subpath"),
                 py::arg("name") = "")
            .def("flatten_scene_instance", &NodeFlattenSceneInstance)
            .def("inspect_override_repair", &NodeInspectOverrideRepair)
            .def("apply_safe_override_repairs", &NodeApplySafeOverrideRepairs)
            .def("rebind_property_override",
                 &NodeRebindPropertyOverride,
                 py::arg("old_target"),
                 py::arg("old_property"),
                 py::arg("new_target"),
                 py::arg("new_property") = "")
            .def("delete_property_override",
                 &NodeDeletePropertyOverride,
                 py::arg("target"),
                 py::arg("property"))
            .def("remove_child", &NodeRemoveChild, py::arg("child"), py::arg("delete") = false)
            .def("remove", [](PyNodeHandle& handle, bool delete_node) -> py::object {
                Node* node = handle.Resolve();
                Node* parent = node->GetParent();
                if (IsSceneScriptRuntimeMutation()) {
                    Node* script_root = PythonScriptRunner::GetExecutingSceneScriptRoot();
                    if (script_root != nullptr &&
                        (node == script_root || !IsNodeAccessibleInActivePlayScript(parent))) {
                        parent = nullptr;
                    }
                }
                if (parent == nullptr) {
                    if (delete_node) {
                        throw std::invalid_argument("cannot remove the root node through a node handle");
                    }
                    return py::none();
                }
                PyNodeHandle parent_handle = MakeTypedNodeHandle(
                        parent,
                        PyNodeOwnership::Borrowed,
                        handle.state ? handle.state->context : nullptr,
                        handle.state ? handle.state->scene_epoch : 0);
                return NodeRemoveChild(parent_handle, handle, delete_node);
            }, py::arg("delete") = true)
            .def("reparent", &NodeReparent, py::arg("parent"))
            .def("get", &NodeGetProperty, py::arg("property"))
            .def("get_property", &NodeGetProperty, py::arg("property"))
            .def("set", &NodeSetProperty, py::arg("property"), py::arg("value"))
            .def("set_property", &NodeSetProperty, py::arg("property"), py::arg("value"))
            .def("property_names", &NodeGetPropertyNames)
            .def("to_dict", &NodeToDict)
            .def("__repr__", [](const PyNodeHandle& handle) {
                if (!NodeIsValid(handle)) {
                    return std::string("<gobot.Node invalid>");
                }
                return "<gobot." + NodeTypeName(handle) + " name='" + NodeGetName(handle) + "'>";
            });

    node3d_class
            .def_property("position",
                          [](const PyNode3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Node3D>()->GetPosition());
                          },
                          [](PyNode3DHandle& handle, const py::handle& value) {
                              Node3D* node = handle.ResolveAs<Node3D>();
                              ExecuteSetNodeProperty(node, "position", Variant(PythonToVector3(value)));
                          })
            .def_property("rotation_degrees",
                          [](const PyNode3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Node3D>()->GetEulerDegree());
                          },
                          [](PyNode3DHandle& handle, const py::handle& value) {
                              Node3D* node = handle.ResolveAs<Node3D>();
                              ExecuteSetNodeProperty(node, "rotation_degrees", Variant(PythonToVector3(value)));
                          })
            .def_property("scale",
                          [](const PyNode3DHandle& handle) {
                              return Vector3ToPython(handle.ResolveAs<Node3D>()->GetScale());
                          },
                          [](PyNode3DHandle& handle, const py::handle& value) {
                              Node3D* node = handle.ResolveAs<Node3D>();
                              ExecuteSetNodeProperty(node, "scale", Variant(PythonToVector3(value)));
                          })
            .def_property("visible",
                          [](const PyNode3DHandle& handle) {
                              return handle.ResolveAs<Node3D>()->IsVisible();
                          },
                          [](PyNode3DHandle& handle, bool visible) {
                              Node3D* node = handle.ResolveAs<Node3D>();
                              ExecuteSetNodeProperty(node, "visible", Variant(visible));
                          })
            .def("set_global_transform",
                          [](PyNode3DHandle& handle,
                             const py::handle& position,
                             const py::handle& orientation) {
                              ExecuteSetNode3DTransform(
                                      handle.ResolveAs<Node3D>(),
                                      PythonToTransformWxyz(position, orientation),
                                      true,
                                      handle.state ? handle.state->context : nullptr);
                          })
            .def("set_transform",
                          [](PyNode3DHandle& handle,
                             const py::handle& position,
                             const py::handle& orientation) {
                              ExecuteSetNode3DTransform(
                                      handle.ResolveAs<Node3D>(),
                                      PythonToTransformWxyz(position, orientation),
                                      false,
                                      handle.state ? handle.state->context : nullptr);
                          });
}

} // namespace gobot::python
