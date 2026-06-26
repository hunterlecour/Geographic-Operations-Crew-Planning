SELECT
    pm.ProjectID,
    pm.HomeownerName,
    pm.Address,
    pm.City,
    pm.County,
    pm.State,
    pm.ZipCode,
    pm.Latitude,
    pm.Longitude,
    pm.Region,
    pm.SalesRep,
    ps.ProjectManager,
    pm.EstimatedContractValue,
    pm.SystemSizeKW,
    pm.UtilityCompany,
    pm.BuildingDepartment,

    install_current.StatusName AS InstallStatus,
    electrical_current.StatusName AS ElectricalStatus,

    ps.InstallReadyDate,
    ps.InstallScheduledDate,
    ps.InstallCompleteDate,
    ps.ElectricalReadyDate,
    ps.ElectricalScheduledDate

FROM project_master pm

LEFT JOIN project_schedule ps
    ON pm.ProjectID = ps.ProjectID

LEFT JOIN (
    SELECT 
        ProjectID, 
        StatusName, 
        StatusUpdateDate
    FROM project_status_notes
    WHERE StatusType = 'Install'
      AND Value1 = 1
) install_current
    ON pm.ProjectID = install_current.ProjectID

LEFT JOIN (
    SELECT 
        ProjectID, 
        StatusName, 
        StatusUpdateDate
    FROM project_status_notes
    WHERE StatusType = 'Electrical'
      AND Value1 = 1
) electrical_current
    ON pm.ProjectID = electrical_current.ProjectID;