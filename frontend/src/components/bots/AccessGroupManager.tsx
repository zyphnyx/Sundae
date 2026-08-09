import { useEffect, useMemo, useRef, useState } from "react";
import { accessGroupsApi } from "../../api/endpoints";
import { useT } from "../../i18n";
import type { AccessGroup, OrgMember } from "../../types";
import "./AccessGroupManager.css";

interface AccessGroupManagerProps {
    open: boolean;
    organizationId: string;
    groups: AccessGroup[];
    members: OrgMember[];
    membersLoaded: boolean;
    membersLoading: boolean;
    membersError?: string;
    onRetryMembers: () => void;
    onClose: () => void;
    onGroupsChange: (groups: AccessGroup[]) => void;
}

type SaveState = "idle" | "loading" | "error" | "success";

function CloseIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path strokeLinecap="round" d="m6 6 8 8m0-8-8 8" />
        </svg>
    );
}

function PlusIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8">
            <path strokeLinecap="round" d="M10 4v12M4 10h12" />
        </svg>
    );
}

function SearchIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="1.8">
            <circle cx="8.8" cy="8.8" r="5.3" />
            <path strokeLinecap="round" d="m13 13 3.5 3.5" />
        </svg>
    );
}

function UsersIcon() {
    return (
        <svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <circle cx="9" cy="8" r="3" />
            <path strokeLinecap="round" d="M3 19c0-2.8 2.7-5 6-5 1.4 0 2.7.4 3.7 1" />
            <circle cx="17" cy="9" r="2.4" />
            <path strokeLinecap="round" d="M15.7 14.3c3.1-.6 5.3 1.5 5.3 4.2" />
        </svg>
    );
}

function memberName(member: OrgMember) {
    return [member.first_name, member.last_name].filter(Boolean).join(" ") || member.email;
}

function sortGroups(groups: AccessGroup[]) {
    return [...groups].sort((a, b) => a.name.localeCompare(b.name));
}

export default function AccessGroupManager({
    open,
    organizationId,
    groups,
    members,
    membersLoaded,
    membersLoading,
    membersError,
    onRetryMembers,
    onClose,
    onGroupsChange,
}: AccessGroupManagerProps) {
    const t = useT();
    const dialogRef = useRef<HTMLDialogElement>(null);
    const firstActionRef = useRef<HTMLButtonElement>(null);
    const successTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
    const [selectedGroupId, setSelectedGroupId] = useState<string>("__new__");
    const [name, setName] = useState("");
    const [description, setDescription] = useState("");
    const [selectedMemberIds, setSelectedMemberIds] = useState<string[]>([]);
    const [memberSearch, setMemberSearch] = useState("");
    const [nameTouched, setNameTouched] = useState(false);
    const [saveState, setSaveState] = useState<SaveState>("idle");
    const [requestError, setRequestError] = useState("");
    const [deletePhrase, setDeletePhrase] = useState("");
    const [deleting, setDeleting] = useState(false);

    const selectedGroup = groups.find((group) => group.id === selectedGroupId) ?? null;
    const isNew = selectedGroupId === "__new__";
    const eligibleMembers = useMemo(
        () => members.filter((member) => member.org_role !== "admin"),
        [members],
    );
    const normalizedSearch = memberSearch.trim().toLocaleLowerCase();
    const filteredMembers = eligibleMembers.filter((member) => (
        !normalizedSearch
        || `${memberName(member)} ${member.email}`.toLocaleLowerCase().includes(normalizedSearch)
    ));
    const nameError = nameTouched && !name.trim() ? t("bots.groupNameRequired") : "";
    const busy = saveState === "loading" || deleting;

    const hydrateEditor = (group: AccessGroup | null) => {
        setName(group?.name ?? "");
        setDescription(group?.description ?? "");
        setSelectedMemberIds(group?.member_ids ?? []);
        setMemberSearch("");
        setNameTouched(false);
        setRequestError("");
        setSaveState("idle");
        setDeletePhrase("");
    };

    useEffect(() => {
        const dialog = dialogRef.current;
        if (!dialog) return;
        if (open && !dialog.open) {
            dialog.showModal();
            const initial = groups[0] ?? null;
            setSelectedGroupId(initial?.id ?? "__new__");
            hydrateEditor(initial);
            window.setTimeout(() => firstActionRef.current?.focus(), 0);
        } else if (!open && dialog.open) {
            dialog.close();
        }
    }, [open, groups]); // Group updates do not reset an already-open dialog.

    useEffect(() => () => {
        if (successTimerRef.current) clearTimeout(successTimerRef.current);
    }, []);

    useEffect(() => {
        if (!membersLoaded) return;
        const eligibleIds = new Set(eligibleMembers.map((member) => member.user_id));
        setSelectedMemberIds((current) => current.filter((id) => eligibleIds.has(id)));
    }, [eligibleMembers, membersLoaded]);

    const chooseGroup = (group: AccessGroup) => {
        if (busy) return;
        setSelectedGroupId(group.id);
        hydrateEditor(group);
    };

    const startNewGroup = () => {
        if (busy) return;
        setSelectedGroupId("__new__");
        hydrateEditor(null);
    };

    const toggleMember = (userId: string) => {
        setSelectedMemberIds((current) => (
            current.includes(userId)
                ? current.filter((id) => id !== userId)
                : [...current, userId]
        ));
    };

    const markSuccess = () => {
        setSaveState("success");
        if (successTimerRef.current) clearTimeout(successTimerRef.current);
        successTimerRef.current = setTimeout(() => setSaveState("idle"), 1200);
    };

    const saveGroup = async () => {
        setNameTouched(true);
        if (!name.trim() || busy) return;
        setSaveState("loading");
        setRequestError("");
        try {
            if (isNew) {
                const response = await accessGroupsApi.create(organizationId, {
                    name: name.trim(),
                    description: description.trim() || null,
                    member_ids: selectedMemberIds,
                });
                const nextGroups = sortGroups([...groups, response.data]);
                onGroupsChange(nextGroups);
                setSelectedGroupId(response.data.id);
                hydrateEditor(response.data);
            } else if (selectedGroup) {
                const response = await accessGroupsApi.update(organizationId, selectedGroup.id, {
                    name: name.trim(),
                    description: description.trim() || null,
                    member_ids: selectedMemberIds,
                });
                const nextGroups = sortGroups(
                    groups.map((group) => group.id === response.data.id ? response.data : group),
                );
                onGroupsChange(nextGroups);
                hydrateEditor(response.data);
            }
            markSuccess();
        } catch (error: unknown) {
            const apiError = error as { response?: { status?: number } };
            setSaveState("error");
            setRequestError(
                apiError.response?.status === 409
                    ? t("bots.groupDuplicateError")
                    : t("bots.groupSaveError"),
            );
        }
    };

    const deleteGroup = async () => {
        if (!selectedGroup || deletePhrase !== selectedGroup.name || busy) return;
        setDeleting(true);
        setRequestError("");
        try {
            await accessGroupsApi.delete(organizationId, selectedGroup.id);
            const nextGroups = groups.filter((group) => group.id !== selectedGroup.id);
            onGroupsChange(nextGroups);
            const nextSelection = nextGroups[0] ?? null;
            setSelectedGroupId(nextSelection?.id ?? "__new__");
            hydrateEditor(nextSelection);
        } catch {
            setSaveState("error");
            setRequestError(t("bots.groupDeleteError"));
        } finally {
            setDeleting(false);
        }
    };

    return (
        <dialog
            ref={dialogRef}
            className="access-group-dialog"
            aria-labelledby="access-group-dialog-title"
            aria-describedby="access-group-dialog-description"
            onCancel={(event) => {
                if (busy) event.preventDefault();
                else onClose();
            }}
            onKeyDown={(event) => {
                if (event.key !== "Escape") return;
                event.preventDefault();
                if (!busy) onClose();
            }}
            onClick={(event) => {
                if (event.target === dialogRef.current && !busy) onClose();
            }}
            onClose={onClose}
        >
            <div className="access-group-manager" data-status={saveState} aria-busy={busy}>
                <header className="access-group-manager__header">
                    <div>
                        <h2 id="access-group-dialog-title">{t("bots.groupManagerTitle")}</h2>
                        <p id="access-group-dialog-description">{t("bots.groupManagerDesc")}</p>
                    </div>
                    <button
                        type="button"
                        className="access-group-manager__close"
                        onClick={onClose}
                        disabled={busy}
                        aria-label={t("common.close")}
                    >
                        <CloseIcon />
                    </button>
                </header>

                <div className="access-group-manager__body">
                    <aside className="access-group-registry" aria-label={t("bots.groupRegistryLabel")}>
                        <div className="access-group-registry__top">
                            <div>
                                <strong>{t("bots.groupRegistryTitle")}</strong>
                                <span>{t("bots.groupRegistryCount").replace("{n}", String(groups.length))}</span>
                            </div>
                            <button ref={firstActionRef} type="button" onClick={startNewGroup} disabled={busy}>
                                <PlusIcon />
                                {t("bots.createGroupShort")}
                            </button>
                        </div>

                        {groups.length === 0 ? (
                            <div className="access-group-registry__empty">
                                <UsersIcon />
                                <strong>{t("bots.noGroupsTitle")}</strong>
                                <span>{t("bots.noGroupsDesc")}</span>
                            </div>
                        ) : (
                            <div className="access-group-registry__list">
                                {groups.map((group) => (
                                    <button
                                        type="button"
                                        key={group.id}
                                        onClick={() => chooseGroup(group)}
                                        data-active={selectedGroupId === group.id ? "true" : "false"}
                                        aria-pressed={selectedGroupId === group.id}
                                        disabled={busy}
                                    >
                                        <span>
                                            <strong>{group.name}</strong>
                                            <small>{group.description || t("bots.groupNoDescription")}</small>
                                        </span>
                                        <span>
                                            {t("bots.groupRegistryMeta")
                                                .replace("{members}", String(group.member_count))
                                                .replace("{bots}", String(group.bot_count))}
                                        </span>
                                    </button>
                                ))}
                            </div>
                        )}
                    </aside>

                    <section className="access-group-editor" aria-labelledby="access-group-editor-title">
                        <header className="access-group-editor__head">
                            <div>
                                <h3 id="access-group-editor-title">
                                    {isNew ? t("bots.createGroupTitle") : t("bots.editGroupTitle")}
                                </h3>
                                <p>{t("bots.groupEditorDesc")}</p>
                            </div>
                            {!isNew && selectedGroup && (
                                <span>{t("bots.groupBotImpact").replace("{n}", String(selectedGroup.bot_count))}</span>
                            )}
                        </header>

                        <div className="access-group-editor__fields">
                            <div className="access-group-editor__field">
                                <label htmlFor="access-group-name">{t("bots.groupNameLabel")}</label>
                                <input
                                    id="access-group-name"
                                    type="text"
                                    value={name}
                                    onChange={(event) => {
                                        setName(event.target.value);
                                        if (nameTouched) setRequestError("");
                                    }}
                                    onBlur={() => setNameTouched(true)}
                                    placeholder={t("bots.groupNamePlaceholder")}
                                    maxLength={80}
                                    disabled={busy}
                                    aria-required="true"
                                    aria-invalid={Boolean(nameError)}
                                    aria-describedby="access-group-name-help"
                                />
                                <p id="access-group-name-help" data-error={nameError ? "true" : "false"}>
                                    {nameError || t("bots.groupNameHelp")}
                                </p>
                            </div>

                            <div className="access-group-editor__field">
                                <label htmlFor="access-group-description">{t("bots.groupDescriptionLabel")}</label>
                                <input
                                    id="access-group-description"
                                    type="text"
                                    value={description}
                                    onChange={(event) => setDescription(event.target.value)}
                                    placeholder={t("bots.groupDescriptionPlaceholder")}
                                    maxLength={240}
                                    disabled={busy}
                                    aria-describedby="access-group-description-help"
                                />
                                <p id="access-group-description-help">{t("bots.groupDescriptionHelp")}</p>
                            </div>
                        </div>

                        <div className="access-group-members">
                            <div className="access-group-members__head">
                                <div>
                                    <strong>{t("bots.groupMembersTitle")}</strong>
                                    <span>{t("bots.selectedMembers").replace("{n}", String(selectedMemberIds.length))}</span>
                                </div>
                                {selectedMemberIds.length > 0 && (
                                    <button type="button" onClick={() => setSelectedMemberIds([])} disabled={busy}>
                                        {t("bots.clearSelection")}
                                    </button>
                                )}
                            </div>

                            <label className="access-group-members__search" htmlFor="access-group-member-search">
                                <span>{t("bots.memberSearchLabel")}</span>
                                <div>
                                    <SearchIcon />
                                    <input
                                        id="access-group-member-search"
                                        type="search"
                                        value={memberSearch}
                                        onChange={(event) => setMemberSearch(event.target.value)}
                                        placeholder={t("bots.memberSearchPlaceholder")}
                                        disabled={busy || membersLoading}
                                    />
                                </div>
                            </label>

                            <div className="access-group-members__list" aria-busy={membersLoading}>
                                {membersLoading && (
                                    <div className="access-group-members__state" role="status">{t("bots.membersLoading")}</div>
                                )}
                                {!membersLoading && membersError && (
                                    <div className="access-group-members__state" role="alert">
                                        <span>{membersError}</span>
                                        <button type="button" onClick={onRetryMembers}>{t("bots.retryMembers")}</button>
                                    </div>
                                )}
                                {!membersLoading && !membersError && filteredMembers.length === 0 && (
                                    <div className="access-group-members__state">
                                        {normalizedSearch ? t("bots.noMemberResults") : t("bots.noEligibleMembers")}
                                    </div>
                                )}
                                {!membersLoading && !membersError && filteredMembers.map((member) => {
                                    const selected = selectedMemberIds.includes(member.user_id);
                                    return (
                                        <label key={member.user_id} className="access-group-member" data-selected={selected ? "true" : "false"}>
                                            <input
                                                type="checkbox"
                                                checked={selected}
                                                onChange={() => toggleMember(member.user_id)}
                                                disabled={busy}
                                            />
                                            <span aria-hidden="true">
                                                {(member.first_name?.[0] || member.email[0] || "?").toLocaleUpperCase()}
                                            </span>
                                            <span>
                                                <strong>{memberName(member)}</strong>
                                                <small>{member.email}</small>
                                            </span>
                                            <small>{selected ? t("bots.memberSelected") : t("bots.memberSelect")}</small>
                                        </label>
                                    );
                                })}
                            </div>
                        </div>

                        {requestError && (
                            <p className="access-group-editor__error" role="alert">{requestError}</p>
                        )}

                        {!isNew && selectedGroup && (
                            <div className="access-group-danger">
                                <div>
                                    <strong>{t("bots.deleteGroupTitle")}</strong>
                                    <span>{t("bots.deleteGroupDesc").replace("{n}", String(selectedGroup.bot_count))}</span>
                                </div>
                                <label htmlFor="access-group-delete-confirm">
                                    {t("bots.deleteGroupConfirm").replace("{name}", selectedGroup.name)}
                                </label>
                                <div>
                                    <input
                                        id="access-group-delete-confirm"
                                        type="text"
                                        value={deletePhrase}
                                        onChange={(event) => setDeletePhrase(event.target.value)}
                                        disabled={busy}
                                        autoComplete="off"
                                    />
                                    <button
                                        type="button"
                                        onClick={() => void deleteGroup()}
                                        disabled={busy || deletePhrase !== selectedGroup.name}
                                    >
                                        {deleting ? t("bots.deletingGroup") : t("bots.deleteGroup")}
                                    </button>
                                </div>
                            </div>
                        )}

                        <footer className="access-group-editor__actions">
                            <button type="button" onClick={() => void saveGroup()} disabled={busy || membersLoading}>
                                {saveState === "loading"
                                    ? t("bots.savingGroup")
                                    : saveState === "success"
                                        ? t("bots.groupSaved")
                                        : isNew
                                            ? t("bots.createGroup")
                                            : t("bots.saveGroup")}
                            </button>
                            <button type="button" onClick={onClose} disabled={busy}>{t("common.close")}</button>
                        </footer>
                    </section>
                </div>
            </div>
        </dialog>
    );
}
